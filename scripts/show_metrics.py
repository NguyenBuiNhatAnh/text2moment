import json, sys
keys = ["MR-full-R1@0.5", "MR-full-R1@0.7", "MR-full-mAP",
        "MR-long-mAP", "MR-middle-mAP", "MR-short-mAP"]
for n in sys.argv[1:]:
    b = json.load(open(f"results/{n}.json"))["brief"]
    print(f"{n:<22}", {k.replace('MR-full-', '').replace('MR-', ''): b[k] for k in keys})
