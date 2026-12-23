#!/bin/bash
# Watch the patch bank; on change: settle, level what is new, then reload the synth.
#
# --normalize renders only patches whose content it has not measured before
# (.gains.measured) and matches them to fixed levels (.gains.baseline), so one
# new patch costs one measurement and a rename or a trims.txt edit costs none.
#
# The settle loop waits for 5 s of quiet so a file still being written over SMB
# is never measured. Nothing watches the directory while we measure, so compare
# it before and after and go again if something arrived meanwhile.
DIR=/etc/vitalsynth.d
EVENTS=(-e close_write -e moved_to -e moved_from -e delete -e create)
state() { find "$DIR" -maxdepth 1 -type f ! -name '.gains*' -printf '%f %s %T@\n' | sort; }

while true; do
    inotifywait -q --exclude '\.gains' "${EVENTS[@]}" "$DIR" >/dev/null
    while :; do
        while inotifywait -q -t 5 --exclude '\.gains' "${EVENTS[@]}" "$DIR" >/dev/null; do :; done
        before=$(state)
        nice -n 10 /usr/local/bin/vitalsynth --normalize --config /etc/vitalsynth.conf
        [ "$before" = "$(state)" ] && break
    done
    systemctl restart vitalsynth
    echo "patch bank changed — normalized and reloaded"
done
