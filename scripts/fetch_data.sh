#!/usr/bin/env bash
# Resumable, idempotent download of ASVspoof 2019 LA and ASVspoof 5 Track 1 into $DATA.
# Order: 2019 LA -> ASVspoof 5 protocols -> train -> dev -> eval (aa..aj), so a partial run
# still yields a usable reduced-eval tier. Each archive is verified (MD5), extracted and deleted
# before the next starts, so peak disk is ~2x one archive. The WSL disk grows on the Windows
# drive, so free space is checked on /mnt/c and the script waits when it is low.
# Run inside tmux:  tmux new -d -s fetch 'bash scripts/fetch_data.sh'
#
# Opt-in extra target, never run by default:
#   bash scripts/fetch_data.sh la21   ASVspoof 2021 LA eval (audio from Zenodo + keys from
#                                     asvspoof.org) into $DATA/2021; ~7.8 GB, evaluation only.
# Run it after the default download has finished: both share the raw/ and done/ directories and
# compete for the same bandwidth.
set -uo pipefail
TARGET="${1:-asvspoof}"
case "$TARGET" in
  asvspoof|la21) ;;
  *) echo "usage: $0 [asvspoof|la21]" >&2; exit 2 ;;
esac
DATA="${DATA:-$HOME/data/asvspoof}"
HOST_DRIVE="${HOST_DRIVE:-/mnt/c}"
RAW="$DATA/raw"; DONE="$DATA/done"; LOG="$DATA/fetch.log"
MARGIN_GB="${MARGIN_GB:-8}"
mkdir -p "$RAW" "$DONE" "$DATA/2019" "$DATA/5"

log()   { echo "$(date -Is) $*" | tee -a "$LOG"; }
avail() { df -B1 --output=avail "$HOST_DRIVE" | tail -1 | tr -d ' '; }
wait_space() {
  local need=$1
  while [ "$(avail)" -lt "$need" ]; do
    log "waiting for disk: need $((need/1000000000)) GB free on $HOST_DRIVE, have $(( $(avail)/1000000000 )) GB"
    sleep 300
  done
}
extract_2019() {
  if command -v unzip >/dev/null; then unzip -q "$ARCHIVE" -d "$DATA/2019"; else python3 -m zipfile -e "$ARCHIVE" "$DATA/2019"; fi
}
extract_5() { tar -xf "$ARCHIVE" -C "$DATA/5"; }
extract_2021() { mkdir -p "$DATA/2021" && tar -xzf "$ARCHIVE" -C "$DATA/2021"; }

# fetch NAME URL SIZE_BYTES MD5 EXTRACT_FN
fetch() {
  local name=$1 url=$2 size=$3 md5=$4 extract=$5
  [ -f "$DONE/$name.ok" ] && { log "skip $name (done)"; return 0; }
  local attempt
  for attempt in 1 2; do
    wait_space $(( 2*size + MARGIN_GB*1000000000 ))
    log "download $name ($((size/1000000)) MB) attempt $attempt"
    local t0=$SECONDS
    until wget -c -q -t 0 --waitretry=30 --read-timeout=60 -O "$RAW/$name" "$url" 2>>"$LOG"; do
      log "wget retry $name"; sleep 30
    done
    local dt=$(( SECONDS - t0 ))
    [ "$dt" -gt 0 ] && log "fetched $name in ${dt}s (~$(( size*8/dt/1000000 )) Mbit/s incl. resumed part)"
    local got; got=$(md5sum "$RAW/$name" | cut -d' ' -f1)
    if [ "$got" = "$md5" ]; then
      echo "$name $got" >> "$DATA/md5.log"
      log "extract $name"
      if ARCHIVE="$RAW/$name" "$extract"; then
        rm -f "$RAW/$name"; touch "$DONE/$name.ok"; log "done $name"; return 0
      fi
      log "extract FAILED $name"; return 1
    fi
    log "MD5 MISMATCH $name got $got want $md5 (deleting and retrying)"; rm -f "$RAW/$name"
  done
  log "GIVING UP on $name after 2 attempts"; return 1
}

Z19="https://zenodo.org/records/6906306/files"
Z5="https://zenodo.org/records/14498691/files"
Z21="https://zenodo.org/records/4837263/files"
K21="https://www.asvspoof.org/asvspoof2021"

if [ "$TARGET" = la21 ]; then
  # Keys first: small, and the protocol loader needs them before any audio is usable.
  fetch LA-keys-full.tar.gz "$K21/LA-keys-full.tar.gz" 21235082 f052cc2ed276745afa3b5198665d3b26 extract_2021 || exit 1
  fetch ASVspoof2021_LA_eval.tar.gz "$Z21/ASVspoof2021_LA_eval.tar.gz?download=1" 7763666128 2abee34d8b0b91159555fc4f016e4562 extract_2021 || exit 1
  log "la21 archives processed"
  exit 0
fi

fetch LA.zip "$Z19/LA.zip?download=1" 7640952520 30c98f11d8b2bc21f2c257bfd78bb5c5 extract_2019
fetch ASVspoof5_protocols.tar.gz "$Z5/ASVspoof5_protocols.tar.gz?download=1" 20669392 865d0e894ea9f686f0f37e5ae3ae3616 extract_5
fetch flac_T_aa.tar "$Z5/flac_T_aa.tar?download=1" 7522498560 b0cc86b14826a7701b52aad4f53daf9c extract_5
fetch flac_T_ab.tar "$Z5/flac_T_ab.tar?download=1" 7489587200 d05be3f4be7a343fdbdd0ed29fdff2e1 extract_5
fetch flac_T_ac.tar "$Z5/flac_T_ac.tar?download=1" 7497256960 70d1ba4ad75a20aef3dae541fbd321e3 extract_5
fetch flac_T_ad.tar "$Z5/flac_T_ad.tar?download=1" 7509688320 c9bb56af2cc410d98338d74babcb95c9 extract_5
fetch flac_T_ae.tar "$Z5/flac_T_ae.tar?download=1" 7482521600 a3969816982f3e52300d6147ad796df7 extract_5
fetch flac_D_aa.tar "$Z5/flac_D_aa.tar?download=1" 6647265280 df0be44957623991028cce59792beb17 extract_5
fetch flac_D_ab.tar "$Z5/flac_D_ab.tar?download=1" 6641459200 1e8cd685d89b64502692f1bcf1a13db3 extract_5
fetch flac_D_ac.tar "$Z5/flac_D_ac.tar?download=1" 6771660800 5e0031f08c30e4bdbf0c59f91b2d662b extract_5
fetch flac_E_aa.tar "$Z5/flac_E_aa.tar?download=1" 8449781760 a8c800766f3d4ef87971e2b4f29663e2 extract_5
fetch flac_E_ab.tar "$Z5/flac_E_ab.tar?download=1" 8459868160 c35064188f54f07c87aba58de22534a0 extract_5
fetch flac_E_ac.tar "$Z5/flac_E_ac.tar?download=1" 8461475840 ed7cbcd1b2847998b72472ddf6b445e3 extract_5
fetch flac_E_ad.tar "$Z5/flac_E_ad.tar?download=1" 8467200000 626a080e994b05df49c577d7b3dede8d extract_5
fetch flac_E_ae.tar "$Z5/flac_E_ae.tar?download=1" 8456785920 05f19a5e64fa556714ae1b38eb2ea70b extract_5
fetch flac_E_af.tar "$Z5/flac_E_af.tar?download=1" 8457410560 2ca2f52a3bbf827f7ec155ecb47e85d6 extract_5
fetch flac_E_ag.tar "$Z5/flac_E_ag.tar?download=1" 8461946880 671200b5de2fc1e74a563b07b057af8f extract_5
fetch flac_E_ah.tar "$Z5/flac_E_ah.tar?download=1" 8455321600 eaf885b1299a61eb07f71e82e96dba37 extract_5
fetch flac_E_ai.tar "$Z5/flac_E_ai.tar?download=1" 8464230400 b2625683bf440abae2af901a45542ad9 extract_5
fetch flac_E_aj.tar "$Z5/flac_E_aj.tar?download=1" 8623206400 c50281c8233af6f3b0899604d21ade44 extract_5
log "all archives processed"
