# Demo 

## Before you start
```
docker compose up --build -d
docker compose ps                      # 7 services, ollama "healthy"
python scripts/check_pipeline.py       # all four sections should show data (with .venv active)
```
Open three terminals in the repo root:
1. `docker compose logs -f agent`
2. `tail -f logs/alerts.log`
3. a spare one for `python scripts/check_pipeline.py` and `cat shared/state.json`

If you want to watch a loop from the start, run `docker compose restart simulator`. One scenario loop is 345 s.

## Timeline of one loop (seconds after the simulator starts)
| Time | What the "motor" is doing | What you should see |
|---|---|---|
| 0 to 60 | healthy | agent: `healthy -> no_action`; no alert |
| 60 to 105 | inner-race fault, 7 mil | `WARNING` alert + `MEDIUM` ticket ("within 2 weeks") |
| 105 to 150 | inner-race fault, 14 mil | `CRITICAL` alert + `HIGH` ticket |
| 150 to 195 | inner-race fault, 21 mil | `CRITICAL` alert + `HIGH` ticket |
| 195 to 225 | healthy | `no_action` |
| 225 to 270 | outer-race fault, 14 mil | `CRITICAL` alert + `HIGH` ticket ("outer-race") |
| 270 to 315 | ball fault, 21 mil | `CRITICAL` alert + `HIGH` ticket ("ball" / "rolling-element (ball)") |
| 315 to 345 | healthy, loop restarts | `no_action` |
Alerts appear about 10 to 25 s after each change (analytics smoothing, 3-frame vision voting, one agent cycle and CPU LLM latency); a brief `conflict` warning can appear mid-transition if analytics flips before vision.

## What is happening?
1. **The data source.** "The simulator is a real Modbus TCP server. It replays recorded bearing vibration from the CWRU dataset, so everything downstream reads registers the way it would from a real device. Moving to a real machine means changing `MODBUS_HOST` (and `MODBUS_PORT`) in `.env` and, if needed, the register layout in `telegraf.conf`." Show `cat shared/state.json` as the ground truth that only the simulator and camera see.
2. **Ingest.** "Telegraf polls the registers every second into InfluxDB." Run `python scripts/check_pipeline.py` and point at the heartbeat counter increasing.
3. **Predictive + prescriptive.** Show a prediction line: condition, confidence, fault size, anomaly score, urgency, action. "LightGBM classifies the fault and its size, an anomaly score compares against a healthy baseline, and a rule table turns the diagnosis into an action with a time window."
4. **Vision.** "A MobileNetV3 model classifies a thermal image, healthy or faulty. The camera is simulated and shows the image that matches the motor's state." Point at the vision section of `check_pipeline.py`.
5. **The agent.** Watch terminal 1 and 2 through the 7 mil to 14 mil change. "The agent combines both sensors. If they agree it is a confirmed fault; if they disagree it raises a warning for manual inspection. Qwen decides which functions to call, and a rule policy checks the answer, so it cannot skip a required alert, change its severity, or invent an alarm."
6. **Resilience**
   ```
   docker compose stop ollama      # agent log switches to [rules]; alerts keep coming
   docker compose start ollama     # back to [llm] within a minute
   docker compose stop vision      # after ~30 to 40 s: stale-data warning ("Fresh sensor data is missing..."), repeated every 2 min
   docker compose start vision
   ```
7. **Honest limits.** Replayed data, easily separable thermal images, CPU-only LLM. See the README.

## Common Questions
- **Why Modbus?** Lightest common industrial protocol, one dependency, fits the replayed simulator; swapping to OPC UA means a different Telegraf input.
- **Why not let the LLM decide everything?** Small models are unreliable. The policy guarantees required alerts, fixes their severity and rejects invented ones and the system keeps working with the LLM off.
- **How accurate is it?** Train on one load, test on the other: smoothed fault F1 0.962 and 0.999, unsmoothed fault-size F1 0.973 and 0.868. Thermal vision scored 488 of 488 leave-one-load-out, which I treat as optimistic.
- **Why JSON output instead of native tool calling?** Qwen3 4B kept "thinking" until it ran out of tokens (0 of 9 valid calls); schema-constrained output gave 9 of 9 and cut latency to 2 to 12 s. `LLM_MODE=tools` switches back.
- **Does it run on the edge device?** The whole stack used about 4.6 GB of memory, no GPU, and starts with `docker compose up`.