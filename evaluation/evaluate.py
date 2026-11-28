import argparse
import pandas as pd
from pathlib import Path
from collections import Counter
from evaluation.normalize import normalize_for_scoring
from evaluation.metrics import aggregate_counts , jiwer_corpus_metrics , utterance_metrics
from evaluation.error_analysis import add_derived_factors , breakdown_by_factor , mark_examples , substitution_table , token_group_table , word_boundary_errors , word_error_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "derived" / "manifest.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "evaluation"

def read_csv(path : str | Path) -> pd.DataFrame :
    return pd.read_csv(path , encoding = "utf-8-sig")

def train_statistics(manifest : pd.DataFrame) -> tuple[Counter , set[str]] :
    train = manifest[manifest["split"] == "train"]
    counts = Counter(word for (text) in (train["transcript_norm"]) for (word) in (normalize_for_scoring(text).split()))
    return counts , set(train["dialek"].dropna().astype(str))

def evaluate_predictions(predictions : pd.DataFrame , output_dir : str | Path , manifest : pd.DataFrame , verbose : bool = True) -> dict :
    if (predictions["utterance_id"].duplicated().any()) :
        raise ValueError("Ada utterance_id duplikat pada file prediksi.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents = True , exist_ok = True)
    extra = ["utterance_id"] + [column for (column) in (manifest.columns) if (column not in predictions.columns)]
    frame = predictions.merge(manifest[extra] , on = "utterance_id" , how = "left")
    reference = frame["reference"] if ("reference" in frame.columns) else frame["transcript_norm"]
    frame["reference"] = reference.map(normalize_for_scoring)
    frame["prediction"] = frame["prediction"].map(normalize_for_scoring)
    frame = frame[frame["reference"] != ""].reset_index(drop = True)

    rows , alignments = [] , []
    for (ref , hyp) in (zip(frame["reference"] , frame["prediction"])) :
        row , alignment = utterance_metrics(ref , hyp)
        rows.append(row)
        alignments.append(alignment)
    frame = pd.concat([frame , pd.DataFrame(rows)] , axis = 1)
    summary = aggregate_counts(rows)
    summary["n_speakers"] = int(frame["speaker_id"].nunique())
    summary["jiwer"] = jiwer_corpus_metrics(frame["reference"].tolist() , frame["prediction"].tolist())
    summary["jiwer_match"] = bool((abs(summary["jiwer"]["wer"] - summary["wer"]) < 1e-9) and (abs(summary["jiwer"]["cer"] - summary["cer"]) < 1e-9))

    train_counts , train_dialects = train_statistics(manifest)
    frame = mark_examples(add_derived_factors(frame , train_dialects))
    words = word_error_table(alignments , train_counts)
    pairs = pd.concat([substitution_table(alignments) , word_boundary_errors(alignments)] , ignore_index = True)
    columns = ["utterance_id" , "speaker_id" , "kelompok" , "dialek" , "quality" , "segment_duration_s" , "example" , "reference" , "prediction" , "ref_words" , "word_sub" , "word_del" , "word_ins" , "wer" , "cer"]
    frame[[column for (column) in (columns) if (column in frame.columns)]].to_csv(output_dir / "utterances.csv" , index = False , encoding = "utf-8-sig")
    breakdown_by_factor(frame).to_csv(output_dir / "per_factor.csv" , index = False , encoding = "utf-8-sig")
    words.to_csv(output_dir / "word_errors.csv" , index = False , encoding = "utf-8-sig")
    pairs.to_csv(output_dir / "error_pairs.csv" , index = False , encoding = "utf-8-sig")

    if (verbose) :
        print(f"[{output_dir.name}] {summary['n_utterances']} utterance , {summary['n_speakers']} penutur")
        print(f"WER : {summary['wer'] * 100:.2f}% (S = {summary['word_sub']} , D = {summary['word_del']} , I = {summary['word_ins']} , N = {summary['ref_words']})")
        print(f"CER : {summary['cer'] * 100:.2f}% (cek jiwer : {'cocok' if (summary['jiwer_match']) else 'TIDAK cocok'})")
        for (column) in (["freq_bucket" , "token_type"]) :
            print(" , ".join(f"{row[column]} {row['error_rate'] * 100:.1f}% ({row['n_tokens']} token)" for (_ , row) in (token_group_table(words , column).iterrows())))
        print("Pasangan error : " + " , ".join(f"{kind} {count}" for (kind , count) in (pairs.groupby("type")["count"].sum().items())))
        print(f"Hasil disimpan di : {output_dir}")
    return summary

def main() -> None :
    parser = argparse.ArgumentParser(description = "Evaluasi WER / CER corpus-level dan analisis kesalahan dari CSV prediksi.")
    parser.add_argument("--predictions" , required = True , nargs = "+" , help = "CSV prediksi (keluaran scripts/model/predict.py atau pipeline/asr_pipeline.py).")
    parser.add_argument("--manifest" , default = str(DEFAULT_MANIFEST))
    args = parser.parse_args()
    manifest = read_csv(args.manifest)
    for (path) in (map(Path , args.predictions)) :
        evaluate_predictions(read_csv(path) , DEFAULT_RESULTS / path.stem , manifest)
        print()

if (__name__ == "__main__") :
    main()
