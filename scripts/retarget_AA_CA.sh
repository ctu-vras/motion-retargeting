for i in 08 11 13 17 19 22 23 25; do
    ./scripts/retarget_full.sh data/AA_$i/config.yml
done

for i in 09 10 12 14 16 18 22 24 30; do
    ./scripts/retarget_full.sh data/CA_$i/config.yml
done
