import argparse
import sys

from .config import Config
from .evaluate import evaluate, load_cases, markdown_report, regressions
from .hotpot import convert
from .index import Index, build_index
from .llm import make_llm
from .retrieve import Retriever
from .systems import SYSTEMS, run_system


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="graphgauge", description="Ask your documents, and measure the answers.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help_text):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--config", default="configs/ollama.yaml")
        return sub

    sub = command("index", "index a folder of documents")
    sub.add_argument("folder")
    sub.add_argument("--index", default=".index")
    sub = command("ask", "ask one question")
    sub.add_argument("question")
    sub.add_argument("--index", default=".index")
    sub.add_argument("--system", choices=SYSTEMS, default="agent")
    sub = command("eval", "score systems on test cases")
    sub.add_argument("cases")
    sub.add_argument("--index", default=".index")
    sub.add_argument("--systems", default=",".join(SYSTEMS))
    sub.add_argument("--trials", type=int, default=1)
    sub.add_argument("--out", default="runs/latest")
    sub = commands.add_parser("diff", help="exit 1 if the second run is worse than the first")
    sub.add_argument("before")
    sub.add_argument("after")
    sub = commands.add_parser("hotpot", help="prepare a HotpotQA distractor file")
    sub.add_argument("source")
    sub.add_argument("out")
    sub.add_argument("--n", type=int, default=80)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # Windows consoles cannot print every character

    if args.command == "diff":
        found = regressions(args.before, args.after)
        print("\n".join(found) or "no regressions")
        return 1 if found else 0
    if args.command == "hotpot":
        print(f"wrote {convert(args.source, args.out, args.n)} cases to {args.out}")
        return 0

    cfg = Config.load(args.config)
    llm = make_llm(cfg)
    if args.command == "index":
        build_index(llm, cfg, args.folder, args.index)
    else:
        retriever = Retriever(Index(cfg, args.index), llm, cfg)
        if args.command == "ask":
            trace = run_system(args.system, retriever, args.question)
            print(trace.answer or f"no answer ({trace.stop})")
            for chunk_id in dict.fromkeys(trace.citations):
                print(f"  source: {chunk_id}")
            usage = trace.usage
            print(f"  {usage.latency_s:.1f}s, {usage.in_tokens + usage.out_tokens} tokens, ${usage.cost_usd:.5f}")
        else:
            evaluate(retriever, load_cases(args.cases), args.systems.split(","), args.out, args.trials)
            print(f"\n{(__import__('pathlib').Path(args.out) / 'report.md').read_text(encoding='utf-8')}")
    if cfg.prices:
        print(f"total spend recorded: ${llm.spent_usd:.4f} of ${cfg.budget_usd:.2f}")
    return 0
