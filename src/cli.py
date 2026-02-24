"""CLI interface — interactive REPL for the knowledge agent."""

import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from .agent import Agent


console = Console()


def print_banner():
    console.print(Panel.fit(
        "[bold]Webpage Retrieval Agent[/bold]\n"
        "Lazy-loading knowledge system with index-first architecture\n\n"
        "Commands:\n"
        "  [cyan]/add <url> [id] [tags] [--parent <id>][/cyan] — Add a URL to the index\n"
        "  [cyan]/list[/cyan]                          — List all indexes\n"
        "  [cyan]/tree[/cyan]                          — Show index hierarchy tree\n"
        "  [cyan]/children <id>[/cyan]                 — List children of an index\n"
        "  [cyan]/move <id> <parent|root>[/cyan]       — Reparent an index\n"
        "  [cyan]/cache[/cyan]                         — Show cached summaries\n"
        "  [cyan]/clear[/cyan]                         — Clear conversation\n"
        "  [cyan]/clear-cache[/cyan]                   — Clear all cached summaries\n"
        "  [cyan]/remove <id> [--keep-children][/cyan] — Remove an index (cascades by default)\n"
        "  [cyan]/help[/cyan]                          — Show this help\n"
        "  [cyan]/quit[/cyan]                          — Exit\n"
        "\nAsk any question to search the knowledge base.",
        title="WRA",
        border_style="blue",
    ))


def handle_command(agent: Agent, command: str) -> bool:
    """Handle a slash command. Returns True if handled."""
    parts = command.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd == "/quit" or cmd == "/exit":
        console.print("[dim]Goodbye.[/dim]")
        sys.exit(0)

    elif cmd == "/help":
        print_banner()

    elif cmd == "/list":
        entries = agent.registry.list_all()
        if not entries:
            console.print("[dim]No indexes registered yet.[/dim]")
        else:
            from rich.table import Table
            table = Table(title="Registered Indexes", border_style="green")
            table.add_column("ID", style="cyan", no_wrap=True)
            table.add_column("Status", no_wrap=True)
            table.add_column("Tags", no_wrap=True)
            table.add_column("Description", max_width=80)
            for e in entries:
                cached = "[green]cached[/green]" if agent.memory.is_fresh(e.id, e.ttl_days) else "[dim]not fetched[/dim]"
                tags = ", ".join(e.tags) if e.tags else "[dim]none[/dim]"
                desc = e.description[:120] + "..." if len(e.description) > 120 else e.description
                table.add_row(e.id, cached, tags, desc)
            console.print(table)

    elif cmd == "/cache":
        cached = agent.memory.list_cached()
        if not cached:
            console.print("[dim]No cached summaries.[/dim]")
        else:
            for entry in cached:
                tokens = entry.get("token_estimate", "?")
                idx = entry['index_id']
                console.print(f"  [cyan]{idx}[/cyan] {entry['source_url']} (~{tokens} tokens, fetched {entry['fetched_at'][:10]})")

    elif cmd == "/clear":
        agent.reset()
        console.print("[dim]Conversation cleared.[/dim]")

    elif cmd == "/clear-cache":
        count = agent.memory.clear()
        console.print(f"[dim]Cleared {count} cached summaries.[/dim]")

    elif cmd == "/add":
        if not arg:
            console.print("[red]Usage: /add <url> [id] [tags] [--parent <parent_id>][/red]")
            return True
        add_parts = arg.split()
        # Extract --parent flag
        parent_id = ""
        if "--parent" in add_parts:
            pi = add_parts.index("--parent")
            if pi + 1 < len(add_parts):
                parent_id = add_parts[pi + 1]
                add_parts = add_parts[:pi] + add_parts[pi + 2:]
            else:
                console.print("[red]--parent requires a value.[/red]")
                return True
        url = add_parts[0]
        # Auto-generate ID from URL if not provided
        idx_id = add_parts[1] if len(add_parts) > 1 else url.split("/")[-1].split(".")[0].lower().replace(" ", "-")[:30]
        tags = add_parts[2] if len(add_parts) > 2 else ""
        if parent_id and not agent.registry.get(parent_id):
            console.print(f"[red]Parent index '{parent_id}' not found.[/red]")
            return True
        console.print(f"[dim]Adding index for {url}...[/dim]")
        from .tools import add_index
        result = add_index(agent, url=url, id=idx_id, tags=tags, parent_id=parent_id)
        console.print(result)

    elif cmd == "/remove":
        if not arg:
            console.print("[red]Usage: /remove <index_id> [--keep-children][/red]")
            return True
        parts_remove = arg.strip().split()
        remove_id = parts_remove[0]
        keep_children = "--keep-children" in parts_remove
        entry = agent.registry.get(remove_id)
        if not entry:
            console.print(f"[red]Index '{remove_id}' not found.[/red]")
            return True
        children = agent.registry.get_children(remove_id)
        if children and not keep_children:
            child_ids = [c.id for c in children]
            console.print(f"[yellow]Warning: This will also remove {len(child_ids)} descendant(s): {', '.join(child_ids)}[/yellow]")
        cascade = not keep_children
        removed = agent.registry.remove(remove_id, cascade=cascade)
        for rid in removed:
            agent.memory.clear(rid)
        console.print(f"[dim]Removed {len(removed)} index(es): {', '.join(removed)}.[/dim]")

    elif cmd == "/tree":
        entries = agent.registry.list_all()
        if not entries:
            console.print("[dim]No indexes registered yet.[/dim]")
        else:
            from rich.tree import Tree

            def _build_rich_tree(parent_tree, parent_id: str | None):
                children = agent.registry.get_children(parent_id) if parent_id else agent.registry.get_roots()
                for e in sorted(children, key=lambda x: x.id):
                    cached = "[green]cached[/green]" if agent.memory.is_fresh(e.id, e.ttl_days) else "[dim]not fetched[/dim]"
                    child_count = len(agent.registry.get_children(e.id))
                    count_str = f" [cyan]({child_count} children)[/cyan]" if child_count else ""
                    branch = parent_tree.add(f"[bold cyan]{e.id}[/bold cyan] ({cached}){count_str}")
                    _build_rich_tree(branch, e.id)

            tree = Tree("[bold]Index Hierarchy[/bold]", guide_style="blue")
            _build_rich_tree(tree, None)

            # Show orphans
            orphans = agent.registry.get_orphans()
            if orphans:
                orphan_branch = tree.add("[yellow](orphaned)[/yellow]")
                for o in sorted(orphans, key=lambda x: x.id):
                    cached = "[green]cached[/green]" if agent.memory.is_fresh(o.id, o.ttl_days) else "[dim]not fetched[/dim]"
                    orphan_branch.add(f"[bold cyan]{o.id}[/bold cyan] ({cached})")

            console.print(tree)

    elif cmd == "/children":
        if not arg:
            console.print("[red]Usage: /children <index_id>[/red]")
            return True
        target_id = arg.strip()
        entry = agent.registry.get(target_id)
        if not entry:
            console.print(f"[red]Index '{target_id}' not found.[/red]")
            return True
        # Breadcrumb path
        path = agent.registry.get_path(target_id)
        breadcrumb = " > ".join(f"[cyan]{e.id}[/cyan]" for e in path)
        console.print(f"Path: {breadcrumb}\n")
        children = agent.registry.get_children(target_id)
        if not children:
            console.print(f"[dim][{target_id}] has no children.[/dim]")
        else:
            from rich.table import Table
            table = Table(title=f"Children of [{target_id}]", border_style="green")
            table.add_column("ID", style="cyan", no_wrap=True)
            table.add_column("Status", no_wrap=True)
            table.add_column("Children", no_wrap=True)
            table.add_column("Description", max_width=80)
            for c in sorted(children, key=lambda x: x.id):
                cached = "[green]cached[/green]" if agent.memory.is_fresh(c.id, c.ttl_days) else "[dim]not fetched[/dim]"
                grandchild_count = str(len(agent.registry.get_children(c.id)))
                desc = c.description[:120] + "..." if len(c.description) > 120 else c.description
                table.add_row(c.id, cached, grandchild_count, desc)
            console.print(table)

    elif cmd == "/move":
        if not arg:
            console.print("[red]Usage: /move <index_id> <new_parent_id|root>[/red]")
            return True
        move_parts = arg.strip().split()
        if len(move_parts) < 2:
            console.print("[red]Usage: /move <index_id> <new_parent_id|root>[/red]")
            return True
        move_id, new_parent = move_parts[0], move_parts[1]
        entry = agent.registry.get(move_id)
        if not entry:
            console.print(f"[red]Index '{move_id}' not found.[/red]")
            return True
        new_parent_id = None if new_parent.lower() == "root" else new_parent
        if new_parent_id and not agent.registry.get(new_parent_id):
            console.print(f"[red]Parent index '{new_parent_id}' not found.[/red]")
            return True
        if agent.registry.move(move_id, new_parent_id):
            dest = "root" if new_parent_id is None else f"[{new_parent_id}]"
            console.print(f"[dim]Moved [{move_id}] to {dest}.[/dim]")
        else:
            console.print(f"[red]Cannot move [{move_id}]: would create a cycle.[/red]")

    else:
        return False

    return True


def main():
    """Entry point for the CLI."""
    project_dir = Path(".")

    # Check for --project-dir argument
    args = sys.argv[1:]
    if args and args[0] == "--project-dir":
        project_dir = Path(args[1])
        args = args[2:]

    agent = Agent(project_dir=project_dir)
    print_banner()

    # Handle single-shot query from command line
    if args:
        question = " ".join(args)
        console.print(f"\n[bold]Q:[/bold] {question}\n")
        with console.status("[bold blue]Thinking..."):
            answer = agent.ask(question)
        console.print(Markdown(answer))
        return

    # Interactive REPL
    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]>[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        user_input = user_input.strip()
        if not user_input:
            continue

        # Check for commands
        if user_input.startswith("/"):
            if handle_command(agent, user_input):
                continue

        # Regular question — send to agent
        console.print()
        with console.status("[bold blue]Thinking..."):
            answer = agent.ask(user_input)
        console.print(Markdown(answer))


if __name__ == "__main__":
    main()
