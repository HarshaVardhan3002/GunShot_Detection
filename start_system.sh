#!/bin/bash
# Gunshot Localization System - quick launcher
# Usage:
#   ./start_system.sh          # launch the web demo UI
#   ./start_system.sh cli      # run 5 simulated shots in the terminal
#   ./start_system.sh live     # attempt live capture (needs 8-ch hardware)

set -e
cd "$(dirname "$0")"

if [ -d "venv" ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate
fi

case "${1:-web}" in
    web)
        python web_app.py
        ;;
    cli)
        python main.py --simulate --runs 5 --snr-db 35
        ;;
    live)
        python main.py --live --mic_config config/mic_positions.json
        ;;
    *)
        echo "Unknown mode: $1  (use: web | cli | live)"
        exit 1
        ;;
esac
