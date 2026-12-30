"""LangGraph supervisor multi-agent drone system with human approval.

Needs drone_agent_rules.py in the same folder.
pip install langgraph langgraph-checkpoint-sqlite "mavsdk<4"

Test : python3 drone_multiagent.py --demo "take off to 5 m, fly 10 m north, then land"
Fly  : python3 drone_multiagent.py "take off to 5 m, fly 10 m north, then land"
Resume a paused mission: python3 drone_multiagent.py --thread ID   (add --demo if used)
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

def llm_rewrite(goal):
    """Optional: let Qwen turn free English into the supported commands."""
    j = http_json(os.getenv("OLLAMA_URL", "http://localhost:11434") + "/api/chat", {
        "model": os.getenv("MODEL", "qwen2.5:1.5b"), "stream": False,
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content":
            "Rewrite the request using only these commands, comma separated: "
            "take off to N m, fly N m north|south|east|west, land, status, weather. "
            "Reply with the commands only."},
            {"role": "user", "content": goal}]},
        {"content-type": "application/json"})
    return j["message"]["content"]

def build(drone, use_llm, saver):
    tools = make_tools(drone)

    # ---------------- agents ----------------
    async def planner(s: Mission):
        text = await asyncio.to_thread(llm_rewrite, s["goal"]) if use_llm else s["goal"]
        try:
            queue = [list(step) for step in plan(text)]
        except ValueError as e:
            return {"planned": True, "queue": [], "log": [f"planner: {e}"]}
        return {"planned": True, "queue": queue,
                "log": [f"planner: {len(queue)} steps from '{text}'"]}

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
            fix = reflect(error, action, args) if errors < MAX_ERRORS else None
            queue = [list(step) for step in fix[1]] + rest if fix else []
            note = fix[0] if fix else "No safe fix, mission stopped."
            return {"queue": queue, "errors": errors, "drone": await drone.status(),
                    "log": [f"{agent}: {action} failed: {error}", f"reflection: {note}"]}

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
        return {"drone": status, "report": "\n".join(s["log"] + [f"final status: {status}"])}

    # ---------------- supervisor ----------------
    def route(s: Mission):
        if not s["planned"]:
            return "planner"
        if not s["queue"]:
            return "reporter"
        return "flight" if s["queue"][0][0] in CRITICAL else "info"

    g = StateGraph(Mission)
    g.add_node("supervisor", lambda s: {})
    for name, node in [("planner", planner), ("flight", flight_agent),
                       ("info", info_agent), ("reporter", reporter)]:
        g.add_node(name, node)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route, ["planner", "flight", "info", "reporter"])
    for name in ("planner", "flight", "info"):
        g.add_edge(name, "supervisor")
    g.add_edge("reporter", END)
    return g.compile(checkpointer=saver)

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("goal", nargs="?")
    p.add_argument("--demo", action="store_true", help="fake drone")
    p.add_argument("--llm", action="store_true", help="use Qwen to read the goal")
    p.add_argument("--thread", help="mission ID to resume")
    a = p.parse_args()
    thread = a.thread or uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 100}
    drone = FakeDrone() if a.demo else PX4Drone()
    db = "demo_missions.db" if a.demo else "missions.db"

    async with AsyncSqliteSaver.from_conn_string(db) as saver:
        graph = build(drone, a.llm, saver)
        saved = await graph.aget_state(config)
        if saved.values and not saved.next:
            print("Mission already finished:\n" + saved.values["report"]); return
        if not saved.values and not a.goal:
            p.error("give a goal, or --thread with an existing mission ID")
        await drone.connect()
        if a.demo and saved.values.get("drone"):
            drone.s.update(saved.values["drone"])   # restore the fake drone
        start = None if saved.values else {"goal": a.goal, "planned": False, "queue": [],
                 "log": [], "errors": 0, "drone": {}, "report": ""}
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
