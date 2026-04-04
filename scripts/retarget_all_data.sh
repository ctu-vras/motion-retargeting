for i in 17 20 22; do
    ./scripts/retarget_full.sh data/RT_$i/config.yml
done

for i in 06 07 08 10 13 15 16 18 19 20 21 22 23 25; do
    ./scripts/retarget_full.sh data/TH_$i/config.yml
done

for i in 08 11 13 17 19 22 23 25; do
    ./scripts/retarget_full.sh data/AA_$i/config.yml
done

for i in 09 10 12 14 16 18 22 24 30; do
    ./scripts/retarget_full.sh data/CA_$i/config.yml
done

