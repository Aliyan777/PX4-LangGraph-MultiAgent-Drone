# PX4 LangGraph Multi-Agent Drone System

**A Human-in-the-Loop Multi-Agent Drone Control System Using LangGraph, Python, Ollama, Qwen 2.5, and PX4**

## 1. Project Overview

This project implements a multi-agent architecture for autonomous drone mission planning and execution using LangGraph and PX4.

The system uses multiple specialized agents to interpret natural-language commands, plan flight missions, execute drone operations, detect failures, perform reflection-based recovery, and generate mission reports.

Unlike a conventional single-agent architecture, the system uses a supervisor to coordinate multiple agents and control the execution workflow.

Both implementations support human approval before executing critical flight operations.

The project contains two implementations:

### Version 1: Qwen-Driven Multi-Agent System

File: `drone_multiagent_qwen.py`

This implementation uses Qwen 2.5 through Ollama for:

- Supervisor: Selects the next agent.
- Planner: Converts natural-language commands into structured flight operations.
- Reflector: Diagnoses execution failures and supports recovery.
- Reporter: Generates a mission summary.

Python-based guardrails validate the supervisor's decision and determine which agent is actually allowed to execute.

### Version 2: Rule-Based Supervisor Multi-Agent System

File: `drone_multiagent.py`

This implementation uses a deterministic Python supervisor to coordinate the agents.

It includes:

- Planner: Converts user commands into structured operations.
- Flight Agent: Executes critical flight operations after human approval.
- Information Agent: Executes non-critical operations such as status and weather.
- Reporter: Generates the final mission report.

Qwen 2.5 integration is optional and can be enabled using the `--llm` argument to rewrite natural-language commands.

## 2. Key Features

- Multi-agent orchestration using LangGraph.
- Local LLM integration through Ollama and Qwen 2.5.
- Human-in-the-loop approval for critical flight commands.
- Autonomous mission planning.
- Supervisor-based agent coordination.
- Reflection-based error diagnosis and recovery.
- PX4 integration through MAVSDK.
- Persistent mission state using SQLite.
- Mission interruption and resumption.
- Offline testing using FakeDrone.
- Python-based command validation and safety rules.
- Automated mission reporting.

## 3. System Architecture

The system follows a supervisor-based multi-agent architecture.

### Version 1 Architecture

The Qwen-driven implementation contains five specialized agents:

| Agent | Responsibility |
|---|---|
| Supervisor | Selects the next agent using Qwen and Python guardrails. |
| Planner | Converts user instructions into executable commands. |
| Flight Agent | Executes critical flight operations after human approval. |
| Information Agent | Executes status and weather operations. |
| Reflector | Diagnoses failures and determines recovery actions. |
| Reporter | Generates the final mission report using Qwen. |

### Version 2 Architecture

The rule-based implementation contains four specialized agents:

| Agent | Responsibility |
|---|---|
| Supervisor | Determines the next agent using Python routing rules. |
| Planner | Converts user instructions into structured commands. |
| Flight Agent | Executes critical flight operations after human approval. |
| Information Agent | Executes status and weather operations. |
| Reporter | Generates the final mission report. |

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| LangGraph | Multi-agent orchestration |
| Ollama | Local LLM inference |
| Qwen 2.5 | Natural-language understanding and reasoning |
| PX4 | Drone flight-control system |
| MAVSDK | Communication with PX4 |
| SQLite | Persistent mission checkpoints |
| asyncio | Asynchronous execution |
| Open-Meteo API | Weather information |

## 5. Repository Structure

```text
PX4-LangGraph-MultiAgent-Drone/
│
├── drone_multiagent_qwen.py
├── drone_multiagent.py
├── drone_agent_rules.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
└── docs/
    └── architecture.md
```

**Note:** Both multi-agent implementations depend on `drone_agent_rules.py`, which contains the shared drone functionality and command validation logic.

## 6. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/PX4-LangGraph-MultiAgent-Drone.git
```

### Step 2: Navigate to the Project

```bash
cd PX4-LangGraph-MultiAgent-Drone
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows:

```powershell
venv\Scripts\activate
```

Activate on Linux/Ubuntu:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Configure Ollama

Download Ollama:

https://ollama.com/

Download Qwen 2.5:

```bash
ollama pull qwen2.5:1.5b
```

Start the Ollama server:

```bash
ollama serve
```

The default model is:

```text
qwen2.5:1.5b
```

You can change the model using the `MODEL` environment variable.

## 7. Running the System

### Version 1: Qwen-Driven Multi-Agent System

**Offline Demo**

```bash
python drone_multiagent_qwen.py --demo "go up 5 metres, head north for 10 metres and come down"
```

This mode uses FakeDrone and demonstrates:

- Qwen-driven planning and supervision.
- Agent coordination.
- Human approval.
- Tool execution.
- Reflection-based recovery.
- Mission reporting.

**PX4 Simulation**

Ensure that Ollama and PX4 SITL are running and MAVSDK can connect to PX4.

```bash
python drone_multiagent_qwen.py "go up 5 metres, head north for 10 metres and come down"
```

### Version 2: Rule-Based Supervisor Multi-Agent System

**Offline Demo**

```bash
python drone_multiagent.py --demo "take off to 5 m, fly 10 m north, then land"
```

**PX4 Simulation**

```bash
python drone_multiagent.py "take off to 5 m, fly 10 m north, then land"
```

**Enable Qwen-Based Planning**

```bash
python drone_multiagent.py --demo --llm "go up 5 metres, head north for 10 metres and come down"
```

The `--llm` option enables Qwen to rewrite the user's natural-language request into supported drone commands.

## 8. Human-in-the-Loop Approval

The system requires human approval before executing critical flight operations.

Critical operations include:

- Takeoff
- Movement
- Landing

Before executing a critical operation, the system displays:

```text
APPROVAL NEEDED: takeoff {"altitude": 5.0}

Drone: {'alt_m': 0.0, 'in_air': False}

Type yes, no, or q to pause:
```

The user can:

| Input | Action |
|---|---|
| `yes` | Approve the operation. |
| `no` | Reject the operation. |
| `q` | Pause and save the mission. |

This mechanism provides human oversight over critical flight operations.

## 9. Persistent Mission State and Recovery

The system uses LangGraph's SQLite checkpointing to preserve mission state.

This allows the user to pause an ongoing mission and resume it later using its mission ID.

Example:

```text
Mission ID: a1b2c3d4

APPROVAL NEEDED: takeoff
Type yes, no, or q to pause: q

Paused and saved.
```

Resume the mission:

```bash
python drone_multiagent_qwen.py --thread a1b2c3d4
```

For a demo mission:

```bash
python drone_multiagent_qwen.py --demo --thread a1b2c3d4
```

For Version 2:

```bash
python drone_multiagent.py --thread a1b2c3d4
```

For a demo mission:

```bash
python drone_multiagent.py --demo --thread a1b2c3d4
```

**Important:** SQLite preserves the workflow state, but it does not automatically reconnect or restore the physical drone's actual state. Verify the aircraft's real status before resuming any real flight.

## 10. Configuration

| Environment Variable | Default | Purpose |
|---|---|---|
| `MODEL` | `qwen2.5:1.5b` | Ollama model |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint |

Example:

```powershell
$env:MODEL="qwen2.5:1.5b"
$env:OLLAMA_URL="http://localhost:11434"
```

## 11. Safety Considerations

This project is an experimental research prototype and is not certified for autonomous real-world flight.

- Test using PX4 SITL before using physical hardware.
- Human approval is required for critical operations.
- Validate flight commands and telemetry independently.
- SQLite checkpoint recovery must not be confused with actual aircraft-state recovery.
- Weather information must be verified before flight.
- Never treat unavailable weather data as proof of safe conditions.
- Implement and test an independent emergency procedure.
- Do not use the system for unsupervised real-world flights.

## 12. Future Improvements

Potential research and development extensions include:

- Gazebo simulation integration.
- Computer vision-based drone perception.
- Obstacle detection and avoidance.
- Vision-language model integration.
- Intelligent waypoint navigation.
- Battery-aware mission planning.
- Multi-drone coordination.
- Dynamic trajectory planning.
- Autonomous mission monitoring.
- Integration with a dedicated drone vision agent.

## 13. Research Objectives

The project explores the application of multi-agent LLM architectures to autonomous drone systems.

Its primary objectives are:

1. Develop a modular multi-agent architecture for drone mission execution.
2. Investigate local LLM-based reasoning using Qwen 2.5.
3. Implement human oversight for critical drone operations.
4. Develop reflection-based error diagnosis and recovery.
5. Maintain persistent mission state using LangGraph checkpointing.
6. Integrate AI-based decision-making with PX4 flight control.

## 14. License

This project is intended for educational, research, and development purposes. See the LICENSE file for licensing terms.

## Author

Developed as a research project exploring LLM-based multi-agent systems, autonomous drone control, human-in-the-loop decision-making, and PX4 integration.