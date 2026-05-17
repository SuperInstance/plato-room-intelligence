# plato-room-intelligence

**ML-powered room analysis for the PLATO knowledge system.**

Analyzes PLATO rooms to understand tile quality, coherence, topic distribution, and agent behavior patterns. Used to evaluate whether rooms are learning effectively and flagging rooms that need attention.

## What It Does

- **Room health scoring** — Analyzes tile density, confidence distributions, topic coherence
- **Agent behavior analysis** — Tracks which agents contribute to which rooms
- **Emergence detection** — Identifies rooms where tiles are self-reinforcing
- **Quality flags** — Flags low-quality or stale rooms for cleanup

## Architecture

ML model that reads room history and outputs structured analysis.

```
plato_room_intelligence/
├── Cargo.toml          # Rust project
├── src/                 # Model code
├── tests/               # Unit tests
└── README.md            # (this file)
```

## Quick Start

```bash
cargo build --release
cargo test

# Analyze a room (when integrated with PLATO server)
cargo run -- analyze --room fleet-math --depth full
```

## Status

Active development. Part of the PLATO intelligence layer.

---

*Part of the Cocapn fleet. See [SuperInstance/SuperInstance](https://github.com/SuperInstance/SuperInstance) for context.*