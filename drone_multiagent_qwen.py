"""LangGraph multi-agent drone system driven by Qwen (Ollama), with human approval.

Qwen: supervisor, planner, reflector, reporter. Python validates every decision.
Needs drone_agent_rules.py in the same folder.
Test : python3 drone_multiagent_qwen.py --demo "go up 5 metres, head north for 10 metres and come down"
Fly  : the same without --demo
"""
import argparse, asyncio, json, operator, os, uuid
from typing import Annotated, TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from drone_agent_rules import FakeDrone, PX4Drone, http_json, make_tools, plan, reflect

CRITICAL = {"takeoff", "move", "land"}   # need human approval
MAX_ERRORS = 3

# ---------------- custom state (saved after every step) ----------------
class Mission(TypedDict):
    goal: str
    planned: bool
    queue: list                              # remaining [action, args]
    log: Annotated[list, operator.add]       # appended to, never overwritten
    errors: int
    drone: dict                              # last known drone status
    report: str
    next: str
    failure: list                             # [error, action, args] or []

def ask(system, user, schema=None):
    """One Qwen request. Returns None if Ollama cannot be used."""
    body = {"model": os.getenv("MODEL", "qwen2.5:1.5b"), "stream": False,
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    if schema:
        body["format"] = schema
    try:
        j = http_json(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat",
                      body, {"content-type": "application/json"})
        return j["message"]["content"].strip()
    except (OSError, KeyError, ValueError) as e:
        print(f"(Qwen unavailable: {e})")

PLANNER = """Rewrite the request using ONLY these commands, separated by commas:
take off to N m, fly N m north, fly N m south, fly N m east, fly N m west, land, status, weather.
Example request: go up 8 metres then head west 20 metres and come down
Example reply: take off to 8 m, fly 20 m west, land
Reply with the commands only."""

def build(drone, saver):
    tools = make_tools(drone)

    # ---------------- agents ----------------
    async def planner(s: Mission):
        text = await asyncio.to_thread(ask, PLANNER, s["goal"])
        for source, candidate in (("Qwen", text), ("rules", s["goal"])):
            try:
                queue = [list(step) for step in plan(candidate or "?")]
                return {"planned": True, "queue": queue,
                        "log": [f"planner ({source}): {candidate}"]}
            except ValueError as e:
                print(f"(plan from {source} rejected: {e})")
        return {"planned": True, "queue": [], "log": ["planner: could not understand the goal"]}

    async def execute(s: Mission, agent):
        (action, args), rest = s["queue"][0], s["queue"][1:]
        try:
            if action == "move" and not (await drone.status())["in_air"]:
                raise RuntimeError("drone is on the ground")
            result = await tools[action][0](**args)
            return {"queue": rest, "errors": 0, "drone": await drone.status(),
                    "log": [f"{agent}: {action} {args} -> {result}"]}
        except Exception as e:
            error, errors = f"{type(e).__name__}: {e}", s["errors"] + 1
            return {"errors": errors, "failure": [error, action, args], "queue": rest,
                    "drone": await drone.status(),
                    "log": [f"{agent}: {action} failed: {error}"]}

    async def reflector(s: Mission):
        error, action, args = s["failure"]
        why = await asyncio.to_thread(ask, "Explain this drone command failure in one sentence.",
                                      f"Command: {action} {args}. Error: {error}")
        fix = reflect(error, action, args) if s["errors"] < MAX_ERRORS else None
        queue = [list(step) for step in fix[1]] + s["queue"] if fix else []
        return {"failure": [], "queue": queue,
                "log": [f"reflector (Qwen): {why}",
                        f"recovery (rules): {fix[0] if fix else 'mission stopped'}"]}

    async def flight_agent(s: Mission):
        action, args = s["queue"][0]
        # interrupt() pauses and saves here. On resume this node restarts from the top,
        # so nothing that moves the drone may come before this line.
        answer = interrupt({"action": action, "args": args, "drone": await drone.status()})
        if answer != "yes":
            airborne = (await drone.status())["in_air"]
            return {"queue": [["land", {}]] if airborne and action != "land" else [],
                    "log": [f"human: REJECTED {action} {args}"]}
        update = await execute(s, "flight")
        update["log"].insert(0, f"human: approved {action} {args}")
        return update

    async def info_agent(s: Mission):
        return await execute(s, "info")

    async def reporter(s: Mission):
        status = await drone.status()
        facts = "\n".join(s["log"])
        summary = await asyncio.to_thread(ask, "Summarise this drone mission log in 3 short "
            "sentences. Do not invent anything.", facts)
        return {"drone": status, "report":
                f"{facts}\nfinal status: {status}\n\nQwen summary (check against log): {summary}"}

    # ---------------- supervisor ----------------
    def allowed(s: Mission):
        """The only safe next agent for this state."""
        if s["failure"]:
            return "reflector"
        if not s["planned"]:
            return "planner"
        if not s["queue"]:
            return "reporter"
        return "flight" if s["queue"][0][0] in CRITICAL else "info"

    async def supervisor(s: Mission):
        agents = ["planner", "flight", "info", "reflector", "reporter"]
        facts = {"planned": s["planned"], "failed_step": bool(s["failure"]),
                 "next_step": s["queue"][0][0] if s["queue"] else None}
        reply = await asyncio.to_thread(ask,
            "You are a supervisor. Pick the next agent. If failed_step: reflector. "
            "Else if not planned: planner. Else if next_step is null: reporter. "
            "Else if next_step is takeoff, move or land: flight. Otherwise info.",
            json.dumps(facts), {"type": "object", "required": ["agent"], "properties":
                                {"agent": {"type": "string", "enum": agents}}})
        try:
            choice = json.loads(reply)["agent"]
        except (TypeError, ValueError, KeyError):
            choice = None
        right = allowed(s)
        note = f"supervisor (Qwen): {choice}" if choice == right else \
               f"supervisor: Qwen chose {choice}, guardrail changed it to {right}"
        print(note)
        return {"next": right, "log": [note]}

    g = StateGraph(Mission)
    g.add_node("supervisor", supervisor)
    for name, node in [("planner", planner), ("flight", flight_agent),
                       ("info", info_agent), ("reflector", reflector), ("reporter", reporter)]:
        g.add_node(name, node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"],
                            ["planner", "flight", "info", "reflector", "reporter"])
    for name in ("planner", "flight", "info", "reflector"):
        g.add_edge(name, "supervisor")
    g.add_edge("reporter", END)
    return g.compile(checkpointer=saver)

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("goal", nargs="?")
    p.add_argument("--demo", action="store_true", help="fake drone")
    p.add_argument("--thread", help="mission ID to resume")
    a = p.parse_args()
    thread = a.thread or uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    drone = FakeDrone() if a.demo else PX4Drone()
    db = "demo_qwen.db" if a.demo else "qwen_missions.db"

    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build(drone, saver)
        saved = await graph.aget_state(config)
        if saved.values and not saved.next:
            print("Mission already finished:\n" + saved.values["report"]); return
        if not saved.values and not a.goal:
            p.error("give a goal, or --thread with an existing mission ID")
        await drone.connect()
        if a.demo and saved.values.get("drone"):
            drone.s.update(saved.values["drone"])   # restore the fake drone
        start = None if saved.values else {"goal": a.goal, "planned": False, "queue": [],
                 "log": [], "errors": 0, "drone": {}, "report": "",
                 "next": "", "failure": []}
        print(f"Mission ID: {thread}")
        result = await graph.ainvoke(start, config)

        while True:
            pending = [i for t in (await graph.aget_state(config)).tasks for i in t.interrupts]
            if not pending:
                break
            v = pending[0].value
            print(f"\nAPPROVAL NEEDED: {v['action']} {json.dumps(v['args'])}\nDrone: {v['drone']}")
            answer = input("Type yes, no, or q to pause: ").strip().lower()
            if answer == "q":
                print(f"Paused and saved. Resume with: --thread {thread}"); return
            if answer not in ("yes", "no"):
                continue
            result = await graph.ainvoke(Command(resume=answer), config)
        print("\n--- Mission report ---\n" + result["report"])

if __name__ == "__main__":
    asyncio.run(main())
