from pathlib import Path
import pandas as pd

ROOT = Path(".")
PRED_DIR = ROOT / "results" / "predictions" / "real_world"
TARGET_FILE = ROOT / "configs" / "splits" / "target_real_world.csv"

ANNOTATION_FILE = ROOT / "background_annotations.csv"
OUTPUT_FILE = ROOT / "background_failure_results.csv"

CLASSES = [
    "Batteries",
    "Flipflops",
    "Knives",
    "Screwdriver",
    "Telephone",
]

# Only the six required prediction files
PREDICTION_FILES = {
    "fine_tuning_seed42":
        PRED_DIR / "ft_b100_s42_e12_real_world.csv",

    "fine_tuning_seed123":
        PRED_DIR / "ft_b100_s123_e16_real_world.csv",

    "fine_tuning_seed999":
        PRED_DIR / "ft_b100_s999_e15_real_world.csv",

    "linear_probe_seed42":
        PRED_DIR / "lp_b100_s42_e26_real_world.csv",

    "linear_probe_seed123":
        PRED_DIR / "lp_b100_s123_e24_real_world.csv",

    "linear_probe_seed999":
        PRED_DIR / "lp_b100_s999_e16_real_world.csv",
}


def create_annotation_template():
    """
    Select 20 Real World images per class for manual labeling.
    """

    target = pd.read_csv(TARGET_FILE)

    selected = (
        target[target["class"].isin(CLASSES)]
        .groupby("class", group_keys=False)
        .sample(n=20, random_state=42)
        .sort_values(["class", "row_id"])
    )

    selected["background"] = ""
    selected["notes"] = ""

    selected[
        ["row_id", "label", "class", "background", "notes"]
    ].to_csv(ANNOTATION_FILE, index=False)

    print(f"Created: {ANNOTATION_FILE}")
    print("Fill the background column with:")
    print("plain, cluttered, or ambiguous")


def analyze_predictions():
    """
    Compare recall for plain versus cluttered images.
    """

    annotations = pd.read_csv(ANNOTATION_FILE)

    annotations["background"] = (
    annotations["background"]
    .fillna("")
    .astype(str)
    .str.strip()
    )

    if annotations["background"].eq("").any():
       raise ValueError("Some background labels are empty.")

    allowed = {"plain", "cluttered", "ambiguous"}

    invalid = set(annotations["background"]) - allowed
    if invalid:
        raise ValueError(f"Invalid labels found: {invalid}")

    # Exclude ambiguous images
    annotations = annotations[
        annotations["background"].isin(["plain", "cluttered"])
    ].copy()

    all_results = []

    for method_name, prediction_path in PREDICTION_FILES.items():

        if not prediction_path.exists():
            raise FileNotFoundError(
                f"Could not find:\n{prediction_path}"
            )

        predictions = pd.read_csv(prediction_path)

        # Match each prediction to the manually labeled background
        merged = annotations.merge(
            predictions[["row_id", "label", "pred"]],
            on="row_id",
            suffixes=("_annotation", "_prediction"),
        )

        merged["correct"] = (
            merged["label_annotation"] == merged["pred"]
        )

        if method_name.startswith("fine_tuning"):
            method = "Fine-tuning"
        else:
            method = "Linear probe"

        seed = method_name.split("seed")[1]

        for background_type in ["plain", "cluttered"]:

            subset = merged[
                merged["background"] == background_type
            ]

            if len(subset) == 0:
                continue

            # Overall recall for this background type
            all_results.append({
                "method": method,
                "seed": seed,
                "class": "ALL",
                "background": background_type,
                "n_images": len(subset),
                "recall": subset["correct"].mean(),
            })

            # Recall separately for every class
            for class_name in CLASSES:

                class_subset = subset[
                    subset["class"] == class_name
                ]

                if len(class_subset) == 0:
                    continue

                all_results.append({
                    "method": method,
                    "seed": seed,
                    "class": class_name,
                    "background": background_type,
                    "n_images": len(class_subset),
                    "recall": class_subset["correct"].mean(),
                })

    results = pd.DataFrame(all_results)

    results.to_csv(OUTPUT_FILE, index=False)

    summary = (
        results
        .groupby(["method", "class", "background"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            average_recall=("recall", "mean"),
            recall_sd=("recall", "std"),
            average_images=("n_images", "mean"),
        )
    )

    print("\nSUMMARY")
    print(summary.to_string(index=False))

    print(f"\nSaved detailed results to: {OUTPUT_FILE}")


if __name__ == "__main__":

    print("1 = Create annotation template")
    print("2 = Analyze labeled predictions")

    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        create_annotation_template()

    elif choice == "2":
        analyze_predictions()

    else:
        print("Invalid choice.")