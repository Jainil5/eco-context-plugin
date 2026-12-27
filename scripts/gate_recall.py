"""Full haystack: how much gold evidence survives the BM25 first stage, and how little is then embedded (dev split).
Usage: python scripts/gate_recall.py [k=50]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.config import REPO_ROOT, load_config  # noqa: E402
from core.data.longmemeval import load_longmemeval  # noqa: E402
from core.data.split import load_split  # noqa: E402
from core.llm.tokenizer import get_tokenizer  # noqa: E402
from core.retrieval.spans import gate_turns  # noqa: E402

k = int(sys.argv[1].removeprefix("k=")) if len(sys.argv) > 1 else 50
cfg = load_config()
data = REPO_ROOT / cfg["data"]["longmemeval_s"]
dev = set(load_split(REPO_ROOT / cfg["data"]["split_file"], data)["dev"])
tok, recalls, kept, total = get_tokenizer(), [], 0, 0
for q in load_longmemeval(data):
    if q.qid not in dev or q.is_abstention or not q.evidence_turn_ids:
        continue
    turns = gate_turns(q.haystack, q.question, k)
    ids = {t.turn_id for t in turns}
    recalls.append(sum(e in ids for e in q.evidence_turn_ids) / len(q.evidence_turn_ids))
    kept += sum(tok.count(t.text) for t in turns)
    total += sum(tok.count(t.text) for t in q.haystack)
print(f"k={k}: {len(recalls)} questions, gold turns kept {sum(recalls) / len(recalls):.3f}, tokens embedded {kept / total:.3f}")
