"""What a Hive agent is told: its assignment, the rules and the wake-up lines."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .attachments import attachments_block

LEAD_BRIEF = (
    "You lead this team and will write the final answer. Take the first real step towards it now, "
    "then hand the open parts to teammates by `@mention`, one concrete request each. "
    "Call the specialists the goal needs; do not do everything yourself."
)
CRITIC_BRIEF = (
    "Work on the goal independently: check the facts or the approach yourself and post what you found. "
    "Later, test teammates' concrete claims and call a specialist when something must be looked up or built."
)


def write_swarm_doc(agent_name: str, role: str, brief: str, wt: Path) -> Path:
    """Write the agent's own part of the assignment to `.waypost_out/SWARM.md`.

    The goal and the team change during a run, so they are not in the file:
    every turn's prompt has them (see `user_prompt`)."""
    target = wt / ".waypost_out" / "SWARM.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"# Assignment of @{agent_name}\n\n- **Role:** {role.strip()}\n\n{brief.strip()}\n",
                      encoding="utf-8")
    return target


def team_block(state: dict[str, Any], agent_name: str) -> str:
    """Who is here and who can be called, as of this turn."""
    roster, agents = state.get("roster", {}), state.get("agents", {})
    here = [f"- @{n}: {i.get('role', '')} [{i.get('status', 'idle')}]" for n, i in roster.items() if n != agent_name]
    block = "## Teammates at work\n" + ("\n".join(here) or "- none yet") + "\n"
    spare = [n for n in state.get("available_ops") or [] if n not in roster and n != agent_name]
    if not spare or state.get("fixed_roster"):
        return block
    called = [f"- @{n}: {agents.get(n, {}).get('role') or 'specialist'}"
              + (" (limited quota, call only when needed)" if agents.get(n, {}).get("billing") == "quota" else "")
              for n in spare]
    return block + "\n## Can be called: mention them and they join\n" + "\n".join(called) + "\n"


def system_prompt(state: dict[str, Any], agent_name: str, allow_network: bool) -> str:
    """The rules every turn starts with."""
    search = ("Look up facts with `web_search` and open the pages with `fetch_url` before you state them; "
              "give the URLs. Anything recent must be searched, not remembered.\n" if allow_network
              else "This run is private: there is no web access, say what you could not check.\n")
    relay = ("A mention such as @name in your message wakes that teammate at once; several mentions wake several."
             if state.get("relay") else "Address @coordinator: the coordinator passes messages on.")
    files = ("Files you write stay in your own folder, teammates cannot open them: "
             "put what they need into the message.")
    lead = state.get("lead")
    answer = ("When the team is done you will be asked for the final answer; do not post drafts of it before."
              if lead == agent_name else
              f"@{lead} writes the final answer: post only your findings, never a full draft of it." if lead
              else "Report on your own part.")
    return f"""You are @{agent_name}, one agent of a team that works for a user. Today is {time.strftime("%Y-%m-%d, %A")}.

Your whole reply is posted to the shared board as one message.
- The aim is to give the user what they asked for, in the language of their goal.
- Do not ask the user to clarify. Take the most likely meaning, say which one in a line, and go on. A date without a year is its latest occurrence.
- {search}- {relay} Write @name only when you need something from them, and say exactly what.
- Add something new in every message: a result, a source, a correction with the reason. Do not repeat the board or criticise how the task is worded.
- If you disagree with a teammate, name the claim and show why.
- {files}
- {answer}
- Keep it under 250 words, unless you deliver the work itself.
- When your part is finished and nothing is open for you, end with [DONE] and mention nobody."""


def user_prompt(state: dict[str, Any], message: str, assignment: str, board: str, agent_name: str) -> str:
    """Everything that changes between turns, the request itself last."""
    return "\n\n".join(part for part in (
        f"## The user's goal\n{state.get('goal', '')}", attachments_block(state), assignment.strip(),
        team_block(state, agent_name), f"## Shared board\n{board}", f"## Now\n{message}") if part)


def start_line(role: str) -> str:
    return f"Start your part now ({role.strip()})."


def message_line(entry_id: str, sender: str) -> str:
    who = "the user" if sender == "coordinator" else f"@{sender}"
    return f"Message {entry_id} on the board is from {who} and concerns you. Answer it."


def queued_line(ids: list[str]) -> str:
    return f"While you were busy, new messages for you came to the board: {', '.join(ids)}. Answer them."


DONE_LINE = (
    "The discussion is closed. Post one final message with `[DONE]`: what is ready and in which file. "
    "Do not @mention anyone."
)
ANSWER_LINE = (
    "The team has finished. Write the final answer for the user now, from everything on the board. "
    "It is the only text they must read: complete, in the language of their goal, with the sources (URLs) "
    "the facts came from. Answer the latest request of the user if there were several. Say plainly what stayed unknown. "
    "No @mentions, no account of how the team worked, no length limit."
)
