#!/usr/bin/env bash
# Restart the WARP tunnel when YouTube starts refusing the exit IP.
# 2026-12-15: the proxy stayed connectable while every request came back with
# "Sign in to confirm you're not a bot"; a reconnect moved it to a usable IP.
set -u
YTDLP=/opt/omniclip/.venv/bin/yt-dlp
COOK=/opt/omniclip/cookies/youtube.txt
PROXY=http://127.0.0.1:40000
PROBE_ID=jNQXAC9IVRw

result() {
    sudo -u omniclip "$YTDLP" --proxy "$PROXY" --cookies "$COOK" \
        --skip-download --print '%(id)s' "$1" 2>&1 | tail -1
}

check() {
    local out
    out=$(result "https://www.youtube.com/watch?v=$PROBE_ID")
    case "$out" in
        "$PROBE_ID") echo ok ;;
        *) echo "fail: ${out:0:160}" ;;
    esac
}

state=$(check)
echo "$(date -Is) probe: $state"
if [ "${state#fail}" != "$state" ]; then
    echo "reconnecting warp"
    warp-cli --accept-tos disconnect >/dev/null 2>&1 || true
    sleep 4
    warp-cli --accept-tos connect >/dev/null 2>&1 || true
    sleep 12
    echo "after reconnect: $(check)"
fi
