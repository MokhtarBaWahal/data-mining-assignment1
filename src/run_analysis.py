"""Run the full Assignment 1 frequent-pattern mining pipeline.

This script:
- inspects and reduces the dataset,
- runs Task 2a support/confidence experiments,
- extracts Task 2b product/category and timing rules,
- exports tables, plots, and report-ready metrics.

Usage:
    .venv\\Scripts\\python src\\run_analysis.py
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


@dataclass(frozen=True)
class Task2BSelection:
    antecedent: tuple[str, ...]
    consequent: tuple[str, ...]
    interpretation: str


def _default_paths() -> tuple[Path, Path]:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = Path(os.getenv("DM_DATA_DIR", project_root / "data")).expanduser()
    output_dir = Path(os.getenv("DM_OUTPUT_DIR", project_root / "outputs")).expanduser()
    return data_dir, output_dir


def parse_args() -> argparse.Namespace:
    default_data_dir, default_output_dir = _default_paths()
    parser = argparse.ArgumentParser(
        description="Run the full association-rule mining workflow for Assignment 1."
    )
    parser.add_argument("--data-dir", type=Path, default=default_data_dir)
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument(
        "--inspection-sample-fraction",
        type=float,
        default=float(os.getenv("DM_INSPECTION_SAMPLE_FRACTION", "0.15")),
        help="User sampling fraction used for Task 1 pruning validation.",
    )
    parser.add_argument(
        "--task2a-sample-fraction",
        type=float,
        default=float(os.getenv("DM_TASK2A_SAMPLE_FRACTION", "0.15")),
        help="User sampling fraction used for Task 2a product-level mining.",
    )
    parser.add_argument(
        "--task2b-sample-fraction",
        type=float,
        default=float(os.getenv("DM_TASK2B_SAMPLE_FRACTION", "0.05")),
        help="User sampling fraction used for Task 2b aisle/timing mining.",
    )
    parser.add_argument(
        "--task2a-top-products",
        type=int,
        default=int(os.getenv("DM_TASK2A_TOP_PRODUCTS", "60")),
        help="Keep the top-N products by frequency for Task 2a product-level mining.",
    )
    parser.add_argument(
        "--task2b-top-aisles",
        type=int,
        default=int(os.getenv("DM_TASK2B_TOP_AISLES", "30")),
        help="Keep the top-N aisles by frequency for Task 2b aisle-level mining.",
    )
    return parser.parse_args()


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def _sample_users(orders: pd.DataFrame, fraction: float, seed: int = 42) -> pd.Series:
    return (
        orders["user_id"]
        .drop_duplicates()
        .sample(frac=fraction, random_state=seed)
        .sort_values()
        .reset_index(drop=True)
    )


def _label_itemset(itemset: Iterable[int], name_map: dict[int, str]) -> str:
    names = sorted(name_map.get(int(pid), f"product_{pid}") for pid in itemset)
    return " | ".join(names)


def _hour_bucket(hour: int) -> str:
    if hour < 6:
        return "hour=overnight"
    if hour < 11:
        return "hour=morning"
    if hour < 15:
        return "hour=midday"
    if hour < 19:
        return "hour=afternoon"
    return "hour=evening"


def _pick_rule(
    rules_df: pd.DataFrame,
    selection: Task2BSelection,
) -> dict[str, object] | None:
    antecedent_tokens = frozenset(selection.antecedent)
    consequent_tokens = frozenset(selection.consequent)
    match = rules_df[
        (rules_df["antecedents"] == antecedent_tokens)
        & (rules_df["consequents"] == consequent_tokens)
    ]
    if match.empty:
        return None
    row = match.iloc[0]
    return {
        "antecedent": row["antecedent_label"],
        "consequent": row["consequent_label"],
        "support": round(float(row["support"]), 4),
        "confidence": round(float(row["confidence"]), 4),
        "lift": round(float(row["lift"]), 4),
        "interpretation": selection.interpretation,
    }


def _rules_to_records(rules: pd.DataFrame, limit: int = 5) -> list[dict[str, object]]:
    if rules.empty:
        return []
    trimmed = rules.nlargest(limit, ["lift", "confidence", "support"]).copy()
    records: list[dict[str, object]] = []
    for _, row in trimmed.iterrows():
        records.append(
            {
                "antecedent": row["antecedent_label"],
                "consequent": row["consequent_label"],
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 4),
            }
        )
    return records


def _save_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    data_dir = args.data_dir.expanduser()
    output_dir = args.output_dir.expanduser()
    reduced_dir = output_dir / "reduced"
    output_dir.mkdir(parents=True, exist_ok=True)
    reduced_dir.mkdir(parents=True, exist_ok=True)

    orders_path = data_dir / "orders.csv"
    order_products_path = data_dir / "order_products.csv"
    products_path = data_dir / "products.csv"
    aisles_path = data_dir / "aisles.csv"
    departments_path = data_dir / "departments.csv"
    for path in [
        orders_path,
        order_products_path,
        products_path,
        aisles_path,
        departments_path,
    ]:
        _require_file(path)

    print("Reading source files...")
    orders = pd.read_csv(
        orders_path,
        usecols=["order_id", "user_id", "order_dow", "order_hour_of_day"],
        dtype={
            "order_id": "int32",
            "user_id": "int32",
            "order_dow": "int8",
            "order_hour_of_day": "int8",
        },
    )
    order_products = pd.read_csv(
        order_products_path,
        usecols=["order_id", "product_id", "add_to_cart_order", "reordered"],
        dtype={
            "order_id": "int32",
            "product_id": "int32",
            "add_to_cart_order": "int16",
            "reordered": "int8",
        },
    )
    products = pd.read_csv(
        products_path,
        usecols=["product_id", "product_name", "aisle_id", "department_id"],
        dtype={
            "product_id": "int32",
            "aisle_id": "int16",
            "department_id": "int16",
        },
    )
    aisles = pd.read_csv(aisles_path, dtype={"aisle_id": "int16"})
    departments = pd.read_csv(departments_path, dtype={"department_id": "int16"})

    product_lookup = (
        products.merge(aisles, on="aisle_id", how="left")
        .merge(departments, on="department_id", how="left")
        .copy()
    )

    full_order_count = int(orders["order_id"].nunique())
    full_user_count = int(orders["user_id"].nunique())
    full_product_count = int(products["product_id"].nunique())
    full_order_line_count = int(len(order_products))
    full_basket_sizes = order_products.groupby("order_id").size()
    full_reordered_rate = round(float(order_products["reordered"].mean()), 4)

    print("Preparing Task 1 inspection sample...")
    inspection_users = _sample_users(orders, args.inspection_sample_fraction)
    inspection_orders = orders[orders["user_id"].isin(inspection_users)].copy()
    inspection_order_products = order_products[
        order_products["order_id"].isin(inspection_orders["order_id"])
    ].copy()

    inspection_product_counts = inspection_order_products["product_id"].value_counts()
    inspection_lookup = product_lookup[
        product_lookup["product_id"].isin(inspection_product_counts.index)
    ].copy()
    inspection_basket_sizes = inspection_order_products.groupby("order_id").size()

    inspection_orders.to_csv(reduced_dir / "orders_reduced.csv", index=False)
    inspection_order_products.to_csv(
        reduced_dir / "order_products_reduced.csv", index=False
    )

    task1_summary = pd.DataFrame(
        [
            {
                "metric": "orders",
                "full_data": full_order_count,
                "reduced_data": int(inspection_orders["order_id"].nunique()),
            },
            {
                "metric": "users",
                "full_data": full_user_count,
                "reduced_data": int(inspection_users.nunique()),
            },
            {
                "metric": "order_lines",
                "full_data": full_order_line_count,
                "reduced_data": int(len(inspection_order_products)),
            },
            {
                "metric": "unique_products",
                "full_data": int(order_products["product_id"].nunique()),
                "reduced_data": int(inspection_order_products["product_id"].nunique()),
            },
            {
                "metric": "aisles_covered",
                "full_data": int(product_lookup["aisle_id"].nunique()),
                "reduced_data": int(inspection_lookup["aisle_id"].nunique()),
            },
            {
                "metric": "departments_covered",
                "full_data": int(product_lookup["department_id"].nunique()),
                "reduced_data": int(inspection_lookup["department_id"].nunique()),
            },
        ]
    )
    task1_summary["retained_ratio"] = (
        task1_summary["reduced_data"] / task1_summary["full_data"]
    ).round(4)
    task1_summary.to_csv(output_dir / "task1_summary.csv", index=False)

    basket_plot_data = pd.DataFrame(
        {
            "basket_size": pd.concat(
                [
                    full_basket_sizes.rename("basket_size"),
                    inspection_basket_sizes.rename("basket_size"),
                ],
                ignore_index=True,
            ),
            "dataset": (
                ["Full data"] * len(full_basket_sizes)
                + ["Reduced data"] * len(inspection_basket_sizes)
            ),
        }
    )
    basket_plot_cap = int(full_basket_sizes.quantile(0.99))
    basket_plot_data = basket_plot_data[
        basket_plot_data["basket_size"] <= basket_plot_cap
    ].copy()
    plt.figure(figsize=(8.4, 4.8))
    sns.histplot(
        data=basket_plot_data,
        x="basket_size",
        hue="dataset",
        bins=40,
        stat="density",
        common_norm=False,
        element="step",
        fill=False,
    )
    plt.title("Basket Size Distribution (trimmed at 99th percentile)")
    plt.xlabel("Items per order")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(output_dir / "task1_basket_size_distribution.png", dpi=150)
    plt.close()

    print("Preparing Task 2a mining sample...")
    task2a_users = _sample_users(orders, args.task2a_sample_fraction)
    task2a_orders = orders[orders["user_id"].isin(task2a_users)].copy()
    task2a_order_products = order_products[
        order_products["order_id"].isin(task2a_orders["order_id"])
    ].copy()

    product_support = task2a_order_products["product_id"].value_counts()
    top_product_ids = (
        product_support.head(args.task2a_top_products).index.astype("int32").tolist()
    )
    product_name_map = dict(zip(products["product_id"], products["product_name"]))

    task2a_product_lines = task2a_order_products[
        task2a_order_products["product_id"].isin(top_product_ids)
    ][["order_id", "product_id"]].drop_duplicates()
    product_basket = pd.crosstab(
        task2a_product_lines["order_id"], task2a_product_lines["product_id"]
    ).astype(bool)

    supports = [0.01, 0.015, 0.02]
    confidences = [0.2, 0.3, 0.4, 0.5]
    threshold_rows: list[dict[str, object]] = []
    top_rules_rows: list[dict[str, object]] = []
    baseline_itemsets: pd.DataFrame | None = None
    baseline_rules: pd.DataFrame | None = None

    print("Running Task 2a support/confidence experiments...")
    for min_support in supports:
        frequent_itemsets = apriori(
            product_basket,
            min_support=min_support,
            use_colnames=True,
            max_len=2,
        )
        if frequent_itemsets.empty:
            for min_confidence in confidences:
                threshold_rows.append(
                    {
                        "min_support": min_support,
                        "min_confidence": min_confidence,
                        "num_frequent_itemsets": 0,
                        "num_rules": 0,
                    }
                )
            continue

        frequent_itemsets["itemset_label"] = frequent_itemsets["itemsets"].apply(
            lambda s: _label_itemset(s, product_name_map)
        )
        all_rules = association_rules(
            frequent_itemsets.drop(columns=["itemset_label"]),
            metric="confidence",
            min_threshold=min(confidences),
        )
        if not all_rules.empty:
            all_rules["antecedent_label"] = all_rules["antecedents"].apply(
                lambda s: _label_itemset(s, product_name_map)
            )
            all_rules["consequent_label"] = all_rules["consequents"].apply(
                lambda s: _label_itemset(s, product_name_map)
            )
            all_rules = all_rules.sort_values(
                ["lift", "confidence", "support"], ascending=False
            ).reset_index(drop=True)

        if min_support == supports[0]:
            baseline_itemsets = frequent_itemsets.sort_values(
                ["support", "itemset_label"], ascending=[False, True]
            ).reset_index(drop=True)
            baseline_rules = (
                all_rules[all_rules["confidence"] >= confidences[0]].copy()
                if not all_rules.empty
                else all_rules.copy()
            )

        for min_confidence in confidences:
            filtered_rules = (
                all_rules[all_rules["confidence"] >= min_confidence].copy()
                if not all_rules.empty
                else all_rules.copy()
            )
            threshold_rows.append(
                {
                    "min_support": min_support,
                    "min_confidence": min_confidence,
                    "num_frequent_itemsets": int(len(frequent_itemsets)),
                    "num_rules": int(len(filtered_rules)),
                }
            )
            for row in _rules_to_records(filtered_rules, limit=3):
                row["min_support"] = min_support
                row["min_confidence"] = min_confidence
                top_rules_rows.append(row)

    threshold_df = pd.DataFrame(threshold_rows).sort_values(
        ["min_support", "min_confidence"]
    )
    top_rules_df = pd.DataFrame(top_rules_rows)
    threshold_df.to_csv(output_dir / "task2a_threshold_experiments.csv", index=False)
    top_rules_df.to_csv(output_dir / "task2a_top_rules.csv", index=False)
    if baseline_itemsets is not None:
        baseline_itemsets.to_csv(output_dir / "frequent_itemsets.csv", index=False)
    if baseline_rules is not None:
        baseline_rules.to_csv(output_dir / "association_rules.csv", index=False)

    heatmap_data = threshold_df.pivot(
        index="min_support",
        columns="min_confidence",
        values="num_rules",
    )
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 4.8))
    sns.heatmap(heatmap_data, annot=True, fmt=".0f", cmap="YlGnBu")
    plt.title("Task 2a: Number of Rules by Support and Confidence")
    plt.xlabel("Minimum confidence")
    plt.ylabel("Minimum support")
    plt.tight_layout()
    plt.savefig(output_dir / "task2a_rule_counts.png", dpi=150)
    plt.close()

    top_single_items = (
        task2a_product_lines["product_id"]
        .value_counts(normalize=True)
        .head(15)
        .rename_axis("product_id")
        .reset_index(name="support")
    )
    top_single_items["product"] = top_single_items["product_id"].map(product_name_map)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=top_single_items, x="support", y="product", color="#2A9D8F")
    plt.title("Top Product Supports in the Mining Sample")
    plt.xlabel("Support")
    plt.ylabel("Product")
    plt.tight_layout()
    plt.savefig(output_dir / "top_item_support.png", dpi=150)
    plt.close()

    print("Preparing Task 2b mining sample...")
    task2b_users = _sample_users(orders, args.task2b_sample_fraction)
    task2b_orders = orders[orders["user_id"].isin(task2b_users)].copy()
    task2b_order_products = order_products[
        order_products["order_id"].isin(task2b_orders["order_id"])
    ].copy()

    print("Building Task 2b aisle/timing transactions...")
    timing_merged = (
        task2b_order_products[["order_id", "product_id"]]
        .merge(products[["product_id", "aisle_id"]], on="product_id", how="left")
        .merge(aisles[["aisle_id", "aisle"]], on="aisle_id", how="left")
        .merge(
            task2b_orders[["order_id", "order_dow", "order_hour_of_day"]],
            on="order_id",
            how="left",
        )
    )
    top_aisles = timing_merged["aisle"].value_counts().head(args.task2b_top_aisles).index
    timing_merged = timing_merged[timing_merged["aisle"].isin(top_aisles)].copy()
    timing_merged["aisle_token"] = "aisle=" + timing_merged["aisle"].astype(str)
    timing_merged["dow_token"] = "dow=" + timing_merged["order_dow"].astype(str)
    timing_merged["hour_token"] = timing_merged["order_hour_of_day"].map(_hour_bucket)

    timing_transactions = timing_merged.groupby("order_id").agg(
        aisle_token=("aisle_token", lambda x: sorted(set(x))),
        dow_token=("dow_token", "first"),
        hour_token=("hour_token", "first"),
    )
    timing_transactions["items"] = timing_transactions.apply(
        lambda row: row["aisle_token"] + [row["dow_token"], row["hour_token"]],
        axis=1,
    )

    encoder = TransactionEncoder()
    timing_basket_array = encoder.fit(timing_transactions["items"]).transform(
        timing_transactions["items"]
    )
    timing_basket = pd.DataFrame(timing_basket_array, columns=encoder.columns_)

    timing_itemsets = apriori(
        timing_basket,
        min_support=0.02,
        use_colnames=True,
        max_len=3,
    )
    timing_rules = association_rules(
        timing_itemsets,
        metric="lift",
        min_threshold=1.05,
    )
    timing_rules["antecedent_label"] = timing_rules["antecedents"].apply(
        lambda s: ", ".join(sorted(s))
    )
    timing_rules["consequent_label"] = timing_rules["consequents"].apply(
        lambda s: ", ".join(sorted(s))
    )

    product_category_selections = [
        Task2BSelection(
            antecedent=("aisle=fresh dips tapenades",),
            consequent=("aisle=chips pretzels",),
            interpretation=(
                "Dip purchases are strongly associated with snack purchases, "
                "suggesting a clear cross-sell bundle."
            ),
        ),
        Task2BSelection(
            antecedent=("aisle=bread", "aisle=fresh vegetables"),
            consequent=("aisle=lunch meat",),
            interpretation=(
                "Orders that already contain bread and fresh vegetables frequently "
                "expand into sandwich ingredients."
            ),
        ),
        Task2BSelection(
            antecedent=("aisle=fresh vegetables", "aisle=packaged vegetables fruits"),
            consequent=("aisle=fresh herbs",),
            interpretation=(
                "Produce-heavy baskets often include herbs, consistent with "
                "meal-preparation behavior rather than isolated impulse buys."
            ),
        ),
    ]
    timing_selections = [
        Task2BSelection(
            antecedent=("aisle=yogurt", "hour=morning"),
            consequent=("aisle=milk",),
            interpretation=(
                "Morning baskets with yogurt are much more likely than average to "
                "include milk, which fits breakfast-driven shopping."
            ),
        ),
        Task2BSelection(
            antecedent=("aisle=packaged vegetables fruits", "dow=0"),
            consequent=("aisle=fresh vegetables",),
            interpretation=(
                "On day 0, shoppers buying packaged produce also tend to add fresh "
                "vegetables, indicating a strong produce mission on that day."
            ),
        ),
        Task2BSelection(
            antecedent=("aisle=packaged vegetables fruits", "dow=6"),
            consequent=("aisle=fresh vegetables",),
            interpretation=(
                "A similar effect appears on day 6, suggesting another high-intent "
                "produce shopping window late in the weekly cycle."
            ),
        ),
    ]

    product_category_rows = [
        _pick_rule(timing_rules, selection) for selection in product_category_selections
    ]
    timing_rows = [_pick_rule(timing_rules, selection) for selection in timing_selections]

    if any(row is None for row in product_category_rows + timing_rows):
        raise RuntimeError(
            "A required Task 2b rule was not found. "
            "Review the mining sample or selected candidate rules."
        )

    product_category_df = pd.DataFrame(product_category_rows)
    timing_df = pd.DataFrame(timing_rows)
    product_category_df.to_csv(
        output_dir / "task2b_product_category_rules.csv", index=False
    )
    timing_df.to_csv(output_dir / "task2b_timing_rules.csv", index=False)

    top_products = (
        inspection_order_products["product_id"]
        .value_counts()
        .head(10)
        .rename_axis("product_id")
        .reset_index(name="order_lines")
    )
    top_products["product_name"] = top_products["product_id"].map(product_name_map)
    top_aisle_counts = (
        timing_merged["aisle"]
        .value_counts()
        .head(10)
        .rename_axis("aisle")
        .reset_index(name="order_lines")
    )
    top_department_counts = (
        inspection_order_products.merge(
            products[["product_id", "department_id"]], on="product_id", how="left"
        )
        .merge(
            departments[["department_id", "department"]],
            on="department_id",
            how="left",
        )["department"]
        .value_counts()
        .head(10)
        .rename_axis("department")
        .reset_index(name="order_lines")
    )

    report_payload = {
        "task1": {
            "full_orders": full_order_count,
            "full_users": full_user_count,
            "full_products": full_product_count,
            "full_order_lines": full_order_line_count,
            "full_avg_basket_size": round(float(full_basket_sizes.mean()), 2),
            "full_median_basket_size": round(float(full_basket_sizes.median()), 2),
            "full_reordered_rate": full_reordered_rate,
            "inspection_sample_fraction": args.inspection_sample_fraction,
            "reduced_orders": int(inspection_orders["order_id"].nunique()),
            "reduced_users": int(inspection_users.nunique()),
            "reduced_order_lines": int(len(inspection_order_products)),
            "reduced_products": int(inspection_order_products["product_id"].nunique()),
            "reduced_aisles": int(inspection_lookup["aisle_id"].nunique()),
            "reduced_departments": int(inspection_lookup["department_id"].nunique()),
            "reduced_avg_basket_size": round(float(inspection_basket_sizes.mean()), 2),
            "reduced_median_basket_size": round(
                float(inspection_basket_sizes.median()), 2
            ),
            "alternative_considered": (
                "A direct order sample was considered because it is simpler to "
                "implement, but user sampling preserves repeat-purchase structure."
            ),
            "top_products": top_products[["product_name", "order_lines"]]
            .to_dict(orient="records"),
            "top_aisles": top_aisle_counts.to_dict(orient="records"),
            "top_departments": top_department_counts.to_dict(orient="records"),
        },
        "task2a": {
            "sample_fraction": args.task2a_sample_fraction,
            "top_products_kept": args.task2a_top_products,
            "num_orders": int(product_basket.shape[0]),
            "num_products": int(product_basket.shape[1]),
            "threshold_results": threshold_df.to_dict(orient="records"),
            "best_low_threshold_rules": top_rules_df[
                (top_rules_df["min_support"] == 0.01)
                & (top_rules_df["min_confidence"] == 0.2)
            ]
            .head(3)
            .to_dict(orient="records"),
        },
        "task2b": {
            "sample_fraction": args.task2b_sample_fraction,
            "top_aisles_kept": args.task2b_top_aisles,
            "num_orders": int(timing_basket.shape[0]),
            "num_features": int(timing_basket.shape[1]),
            "product_category_rules": product_category_df.to_dict(orient="records"),
            "timing_rules": timing_df.to_dict(orient="records"),
        },
    }
    _save_json(output_dir / "report_metrics.json", report_payload)

    print(f"Saved Task 1 summary: {output_dir / 'task1_summary.csv'}")
    print(f"Saved Task 2a thresholds: {output_dir / 'task2a_threshold_experiments.csv'}")
    print(f"Saved Task 2b product/category rules: {output_dir / 'task2b_product_category_rules.csv'}")
    print(f"Saved Task 2b timing rules: {output_dir / 'task2b_timing_rules.csv'}")
    print(f"Saved report metrics: {output_dir / 'report_metrics.json'}")


if __name__ == "__main__":
    main()
