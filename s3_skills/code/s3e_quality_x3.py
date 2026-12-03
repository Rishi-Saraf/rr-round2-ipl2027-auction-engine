"""S3e: quality file for sensitivity run X3 = X2 (s3_skills/out/quality_2027.csv) without the contact-quality prior on
part-time bowling: for players with 300 or more balls faced, bowling RAR stays the raw Cautious RAR.
Writes s3_skills/out/quality_2027_x3.csv. Used only by the X3_main / FINAL5 sensitivity rows in the workbook.
Usage: python3 -I s3e_quality_x3.py"""
import sys
sys.path.insert(0, (__import__("os").environ.get("RR_ROOT") or str(next(p for p in __import__("pathlib").Path(__file__).resolve().parents if (p / "lib" / "rr_common.py").exists()))) + "/lib")
import pandas as pd
import rr_common as rc

O = rc.V5 / "s3_skills" / "out"
Q = pd.read_csv(O / "quality_2027.csv")
established_bat = Q.n_bat.fillna(0) >= 300
Q["rar_bowl_blend_lowonly"] = Q.rar_bowl_blend_lowonly.where(~established_bat, Q.rar_bowl)
Q.to_csv(O / "quality_2027_x3.csv", index=False)
print(f"X3: bowling prior removed for {int((established_bat & Q.rar_bowl.notna()).sum())} players with 300+ balls faced")
