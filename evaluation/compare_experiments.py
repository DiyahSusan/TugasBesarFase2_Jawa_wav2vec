import argparse
import pandas as pd
from pathlib import Path

def compare(result_dirs : list[Path] , output_path : Path) -> pd.DataFrame :
    rows = []
    for (result_dir) in (result_dirs) :
        table = pd.read_csv(result_dir / "per_factor.csv" , encoding = "utf-8-sig")
        total = table[table["factor"] == "total"].iloc[0]
        row = {"run" : result_dir.name , **total[["n_utterances" , "wer" , "cer" , "word_sub" , "word_del" , "word_ins"]].to_dict()}
        for (_ , item) in (table[table["factor"].isin(["kelompok" , "speaker_id"])].iterrows()) :
            row[f"wer_{item['value']}"] = item["wer"]
        rows.append(row)
    result = pd.DataFrame(rows)
    output_path.parent.mkdir(parents = True , exist_ok = True)
    result.to_csv(output_path , index = False , encoding = "utf-8-sig")
    return result

def main() -> None :
    parser = argparse.ArgumentParser(description = "Bandingkan beberapa folder hasil evaluasi dalam satu CSV.")
    parser.add_argument("results" , nargs = "+" , help = "Folder hasil , misalnya results/evaluation/baseline_test_greedy")
    parser.add_argument("--output" , required = True , help = "File CSV , misalnya results/comparison/test_final.csv")
    args = parser.parse_args()
    print(compare([Path(path) for (path) in (args.results)] , Path(args.output))[["run" , "wer" , "cer"]].to_string(index = False))

if (__name__ == "__main__") :
    main()
