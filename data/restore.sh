#!/bin/bash
# Put the Google Drive data folder's files where the code expects them (hard links where possible, else copies).
set -e
cd "$(dirname "$0")/.."
put(){ mkdir -p "$(dirname "$2")"; ln -f "$1" "$2" 2>/dev/null || cp -f "$1" "$2"; }
R=canopy/results
mkdir -p $R/big $R/big3 canopy/icesat canopy/handoff
put data/laser/gedi_shots_196x168km.npz $R/big/laser_shots_196x168km.npz
for f in data/laser/icesat2_atl08_parts/*.npz; do [ -e "$f" ] && put "$f" canopy/icesat/$(basename "$f"); done
for f in final_maps.npz wood_maps.npz map_trees_height.npy map_trees_biomass.npy; do [ -e "data/maps/$f" ] && put data/maps/$f $R/$f; done
for f in maps_friends.npz maps_teacher.npz; do [ -e "data/maps/$f" ] && put data/maps/$f $R/big/$f; done
for f in data/maps/maps3_*.npz; do [ -e "$f" ] && put "$f" $R/big3/$(basename "$f"); done
put data/test/test_square_shots.npz $R/shots.npz
for f in data/test/hidden_test_guesses/guess_*_friends.npz data/test/hidden_test_guesses/guess_*_teacher.npz; do [ -e "$f" ] && put "$f" $R/big/$(basename "$f"); done
for f in data/test/hidden_test_guesses/guess3_*.npz; do [ -e "$f" ] && put "$f" $R/big3/$(basename "$f"); done
for f in guess_height_best.npz guess_biomass.npz; do put data/test/hidden_test_guesses/$f $R/$f; done
for f in crowns.npz palms.npz farm_chm.npz; do put data/farm/$f $R/$f; done
for f in data/scores/*.json; do case $(basename $f) in planet_test_scores.json) put $f $R/planet_test.json;; *) put $f $R/$(basename $f);; esac; done
put data/inputs/pack.tar canopy/handoff/pack.tar; put data/inputs/pack.sha canopy/handoff/pack.sha
mkdir -p nisar_output && cp -rln data/radar/nisar_crops/. nisar_output/ 2>/dev/null || cp -rn data/radar/nisar_crops/. nisar_output/
echo "data restored"
