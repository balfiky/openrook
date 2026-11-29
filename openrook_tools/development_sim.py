"""Offline check of the two speeds of development.

Runs the real Life History store, in a temporary directory and with no model,
through a number of scripted experiences. Each experience is a separate
sitting (a conversation of its own) whose digest, scripted here in place of a
model, says the same four things: an interest and an opinion the character did
not have at birth, and a core value and a trait it did. After the supporting
sittings come some that count against the new opinion; the better established
it is by then, the less each of those takes.

The report shows, experience by experience, how far the fast records and the
slow numbers have moved, and when the character would next describe itself.

    python3 -m openrook_tools.development_sim
    python3 -m openrook_tools.development_sim --experiences 12 --against 4 --confidence 0.7
"""

from __future__ import annotations

import argparse
import json
import tempfile

from config.loader import configuration_scope, load_config
from runtime.config import RuntimeConfig
from runtime.developing_self import record_id
from runtime.life_history import LifeHistoryStore

INTEREST, OPINION = "night trains", "sleeper carriages"


class _Digest:
    """Stands in for the model: fixed proposals, each answered with the id it was shown or ``new``."""

    def __init__(self, text: str, state: dict, slow: tuple[tuple[str, str], ...], confidence: float, against: bool):
        self.text, self.state, self.slow, self.confidence, self.against = text, state, slow, confidence, against

    def _answer(self, domain: str, key: str) -> str:
        return record_id(domain, key) if key in self.state.get(domain, {}) else "new"

    def generate(self, system_prompt: str, user_message: str) -> str:
        common = {"confidence": self.confidence, "evidence": self.text, "evidence_kind": "experience",
                  "reason": "The journey kept its attention." if not self.against else "This journey was a poor one."}
        if self.against:
            updates = [{**common, "domain": "opinions", "key": OPINION, "delta": -1,
                        "record": self._answer("opinions", OPINION)}]
        else:
            updates = [
                {**common, "domain": "interests", "key": INTEREST, "delta": 1, "record": self._answer("interests", INTEREST),
                 "questions": ["Which routes still run a sleeper?"]},
                {**common, "domain": "opinions", "key": OPINION, "delta": 1, "record": self._answer("opinions", OPINION),
                 "proposition": "A night on a train is time well spent."},
                *({**common, "domain": domain, "key": key, "delta": 1, "record": record_id(domain, key)}
                  for domain, key in self.slow)]
        return json.dumps({"summary": "A journey.", "confidence": 1.0, "salience": 0.3, "self_updates": updates})


def simulate(experiences: int = 8, against: int = 3, confidence: float = 0.8) -> list[dict]:
    """One row per experience: the fast records, the slow numbers, and the change gathered so far."""
    configuration = load_config()
    soul = configuration.soul
    slow = tuple((domain, next(iter(source))) for domain, source in (
        ("values", soul.core_values), ("traits", soul.initial_traits)) if source)
    rows = []
    with tempfile.TemporaryDirectory(prefix="openrook-development-sim-") as directory, \
            configuration_scope(configuration), LifeHistoryStore(RuntimeConfig(data_dir=directory)) as store:
        born = store.effective_self()
        for index in range(experiences + against):
            counter = index >= experiences
            text = (f"Journey {index}: " + ("the carriage was cold and nobody slept."
                                           if counter else "the sleeper crossed the border at dawn and it watched the whole way."))
            result = store.ingest_external_text(
                title=f"Journey {index}", text=text, source_type="conversation_learning_text",
                source_ref=f"development_sim:{index}", llm_client=_Digest(text, store.effective_self(), slow, confidence, counter))
            state = store.effective_self()
            rows.append({
                "experience": index + 1, "kind": "against" if counter else "for",
                "interest": state["interests"].get(INTEREST, {}).get("weight"),
                "opinion": state["opinions"].get(OPINION, {}).get("confidence"),
                **{f"{domain}:{key}": state[domain][key] - born[domain][key] for domain, key in slow},
                "gathered": state.get("unwritten_change", 0.0),
                "describes_itself": result["development"]["description_due"],
            })
    return rows


def report(rows: list[dict]) -> str:
    slow = [name for name in rows[0] if ":" in name] if rows else []
    header = ["#", "evidence", "interest weight", "opinion confidence", *(f"{name} moved" for name in slow),
              "gathered change", "describes itself"]
    lines = [" | ".join(header), " | ".join("---" for _ in header)]
    for row in rows:
        def shown(value):
            return "(none)" if value is None else f"{value:.3f}"
        lines.append(" | ".join([
            str(row["experience"]), row["kind"], shown(row["interest"]), shown(row["opinion"]),
            *(f"{row[name]:+.3f}" for name in slow), f"{row['gathered']:.2f}", "due" if row["describes_itself"] else ""]))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiences", type=int, default=8, help="separate experiences that support the new records")
    parser.add_argument("--against", type=int, default=3, help="experiences after those that count against the new opinion")
    parser.add_argument("--confidence", type=float, default=0.8, help="the confidence the scripted digest states")
    parser.add_argument("--json", action="store_true", help="print the rows as JSON")
    args = parser.parse_args()
    rows = simulate(args.experiences, args.against, args.confidence)
    print(json.dumps(rows, indent=2) if args.json else report(rows))


if __name__ == "__main__":
    main()
