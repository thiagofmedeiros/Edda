#!/usr/bin/env python3
"""
cli.py -- Laparoscopic Cholecystectomy Surgical Assistant

Usage:
  python cli.py                     # interactive REPL
  python cli.py -q "What is CVS?"  # single question
  python cli.py --demo              # run demo questions
"""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "src"))

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.rule import Rule

    HAS_RICH = True
except ImportError:
    HAS_RICH = False

console = Console() if HAS_RICH else None

DEMO_QUESTIONS = [
    "What is the current step if the surgeon is dissecting Calot's triangle?",
    "What is the next step after identifying the cystic duct and artery?",
    "What are the key safety considerations during cholecystectomy?",
    "What are the risks at the stage of cystic duct dissection?",
    "What is the Critical View of Safety (CVS)?",
    "What are the ERAS recommendations for cholecystectomy?",
    "The gallbladder is retracted superiorly and dissection is being performed "
    "around Calot's triangle. What is the current surgical step and what should be done next?",
]


def run_question(agent, question):
    if HAS_RICH:
        console.print(f"\n[bold cyan]>[/bold cyan] [white]{question}[/white]")
        console.print(Rule("[bold white]Answer[/bold white]", style="white"))
    else:
        print(f"\n> {question}")
    result = agent.ask(question)
    if HAS_RICH:
        console.print(f"[white]{result['answer']}[/white]")
        console.print(f"\n[dim]{result['elapsed']}s[/dim]\n")
    else:
        print(result["answer"])
        print(f"({result['elapsed']}s)\n")


def run_demo(agent):
    if HAS_RICH:
        console.print(Rule("[bold]Running Demo Questions[/bold]", style="cyan"))
    for q in DEMO_QUESTIONS:
        run_question(agent, q)
        time.sleep(0.3)


def run_interactive(agent):
    if HAS_RICH:
        console.print(Panel.fit(
            "[bold cyan]Laparoscopic Cholecystectomy Surgical Assistant[/bold cyan]\n"
            "[dim]LangChain  •  Ollama  •  ChromaDB  •  PubMed[/dim]",
            border_style="cyan"))
        console.print("[dim]Commands: help | demo | quit[/dim]\n")
    else:
        print("=== Surgical Assistant (LangChain) ===\n")
    while True:
        try:
            if HAS_RICH:
                console.print("[bold cyan]Ask:[/bold cyan] ", end="")
            question = input("" if HAS_RICH else "Ask: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.");
            break
        if not question: continue
        low = question.lower()
        if low in ("quit", "exit", "q"): print("Goodbye."); break
        if low == "help": print("Commands: demo | quit | or ask a clinical question"); continue
        if low == "demo": run_demo(agent); continue
        if len(question) < 5: continue
        run_question(agent, question)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-q", "--question", type=str)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if HAS_RICH:
        with console.status("[dim]Loading LangChain agent...[/dim]", spinner="dots"):
            from agent import SurgicalAgentLC
            agent = SurgicalAgentLC()
        console.print("[dim]Agent ready[/dim]")
    else:
        print("Loading...");
        from agent import SurgicalAgentLC;
        agent = SurgicalAgentLC()

    if args.demo:
        run_demo(agent)
    elif args.question:
        run_question(agent, args.question)
    else:
        run_interactive(agent)


if __name__ == "__main__":
    main()
