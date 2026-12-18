#!/bin/sh
# UNO Q: keep the Wi-Fi up so ssh (unoq) and the slides' relay can reach the rig, and write down why it dropped.
#
#   crontab: */2 * * * * /home/arduino/yamabiko/scripts/unoq_wifi_watch.sh
#
# Every run checks wlan0.  When it is down two runs in a row (2-4 min) the radio is turned off and on and the
# saved networks are tried in turn (5 GHz kumakero first, then kumakero2.4).  The log (~/wifi_watch.log) gets a
# line when the link goes down or comes back, with the kernel's and wpa_supplicant's last words on wlan0 (that
# is how 2026-12-17's drop was found: the router's 2.4 GHz beacon announced a channel switch 9 -> 3 that never
# happened, "AP is in CSA process, reject auth", and Linux refused to join until it would).  Only nmcli and
# journalctl as the user arduino (in the netdev group): no root needed.  Over USB, adb shell still gets in
# when the Wi-Fi does not come back.
LOG=/home/arduino/wifi_watch.log
STATE=/tmp/wifi_watch.down
NETS="kumakero kumakero2.4"
touch "$LOG"

now() { date '+%Y-%m-%d %H:%M:%S'; }
link() { nmcli -t -f DEVICE,STATE,CONNECTION dev 2>/dev/null | grep '^wlan0:'; }
why() {
    journalctl --since "-5min" --no-pager -o short-iso 2>/dev/null \
        | grep -E 'wlan0: (AP is|deauth|disassoc|authenticate|associated)|CTRL-EVENT-(DISCONNECTED|SSID-TEMP)|Handshake failed|reason .(ssid|no-secrets|supplicant|config)' \
        | tail -n 6 | sed 's/^/    /'
}

s=$(link)
down=$(cat "$STATE" 2>/dev/null || echo 0)
case "$s" in
wlan0:connected:*)
    if [ "$down" -gt 0 ]; then
        echo "$(now) up again on ${s#wlan0:connected:} ($(ip -4 -o addr show wlan0 | awk '{print $4}')) after $down check(s) down" >> "$LOG"
    fi
    echo 0 > "$STATE"
    ;;
*)
    down=$((down + 1))
    echo "$down" > "$STATE"
    echo "$(now) down ($s), check $down" >> "$LOG"
    [ "$down" -eq 1 ] && why >> "$LOG"
    if [ "$down" -ge 2 ]; then
        nmcli radio wifi off; sleep 3; nmcli radio wifi on; sleep 8
        for n in $NETS; do
            if nmcli --wait 30 con up "$n" >/dev/null 2>&1; then
                echo "$(now) reconnected to $n after a radio restart" >> "$LOG"
                echo 0 > "$STATE"
                break
            fi
            echo "$(now) $n failed:" >> "$LOG"; why >> "$LOG"
        done
    fi
    ;;
esac

# keep the log short
if [ "$(wc -l < "$LOG" 2>/dev/null || echo 0)" -gt 3000 ]; then
    tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi
