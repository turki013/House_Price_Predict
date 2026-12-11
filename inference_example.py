"""Local inference example. Run `python train.py` first, then:

    python inference_example.py
"""
import sys

from aqar_benchmark_mapper import AqarBenchmarkMapper
from predict import load_artifact, predict_property

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def predict_riyadh_property(size, district, bedrooms=None, bathrooms=None,
                            title="", details="") -> dict:
    """Kept for the notebook; delegates to the shared predict.predict_property."""
    return predict_property(load_artifact(), AqarBenchmarkMapper(), size=size,
                            district=district, bedrooms=bedrooms,
                            bathrooms=bathrooms, title=title, details=details)


if __name__ == "__main__":
    res = predict_riyadh_property(
        district="حي النرجس - الرياض", size=320, bedrooms=5, bathrooms=5,
        title="فيلا مودرن فاخرة للبيع في النرجس",
        details="فيلا مودرن درج صالة مصعد راكب مسبح تكييف مخفي غرفة خادمة غرفة سائق شارع 20 شمالي تشطيب راقي",
    )
    print("=" * 60)
    print("RIYADH PROPERTY PRICE ESTIMATE")
    print("=" * 60)
    print(f"district / size        : {res['district']} / {res['size_m2']:.0f} m2 ({res['size_bucket']})")
    print(f"model                  : {res['champion_name']}")
    print(f"estimated price (2016) : {res['predicted_price_2016_sar']:,.0f} SAR")
    print(f"Aqar growth ratio      : x{res['growth_ratio_applied']:.3f}")
    print(f"estimated price (2026) : {res['predicted_price_2026_sar']:,.0f} SAR")
    iv = res.get("prediction_interval")
    if iv:
        print(f"{iv['level']:.0%} interval (2026)    : {iv['lower_2026_sar']:,.0f} - {iv['upper_2026_sar']:,.0f} SAR")
        print(f"note                   : {iv['note']}")
    for w in res["warnings"]:
        print(f"warning                : {w}")
    print("=" * 60)
