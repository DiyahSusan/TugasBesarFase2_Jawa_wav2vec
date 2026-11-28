import argparse
import pandas as pd
from pathlib import Path
from scripts.model import predict
from preprocessing.text import normalize_transcript
from models.inference import DecodingConfig , Transcriber
from evaluation.evaluate import DEFAULT_MANIFEST , DEFAULT_RESULTS , evaluate_predictions , read_csv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = PROJECT_ROOT / "results" / "predictions"
PREDICTION_COLUMNS = ["utterance_id" , "speaker_id" , "kelompok" , "dialek" , "duration_s" , "reference" , "prediction"]

def check_speaker_independence(manifest : pd.DataFrame) -> None :
    splits_per_speaker = manifest.groupby("speaker_id")["split"].nunique()
    leaked = splits_per_speaker[splits_per_speaker > 1].index.tolist()
    if (leaked) :
        raise ValueError(f"Split tidak speaker-independent , penutur ini muncul di lebih dari satu split : {leaked}")

def decoding_name(decoding : DecodingConfig) -> str :
    if (decoding.method == "greedy") :
        return "greedy"
    if (not decoding.lm_path) :
        return "beam"
    return "beam_" + Path(decoding.lm_path).stem.replace("_" , "")

def transcribe_split(asr : Transcriber , manifest_path : Path , split : str , limit : int | None = None , batch_size : int = 4) -> pd.DataFrame :
    frame = predict.select_segments(str(manifest_path) , split , None , limit)
    texts = predict.decode_all(asr , predict.compute_logits(asr , frame , batch_size))
    return pd.DataFrame({
        "utterance_id" : frame["utterance_id"] ,
        "speaker_id" : frame["speaker_id"] ,
        "kelompok" : frame["kelompok"] ,
        "dialek" : frame["dialek"] ,
        "duration_s" : (frame["end_time"] - frame["start_time"]).round(2) ,
        "reference" : frame["transcript_norm"].map(normalize_transcript) ,
        "prediction" : [normalize_transcript(text) for (text) in (texts)] ,
    })

def run_pipeline(asr : Transcriber , model_name : str , manifest_path : Path = DEFAULT_MANIFEST , split : str = "test" , limit : int | None = None , batch_size : int = 4 , predictions_dir : Path = DEFAULT_PREDICTIONS , results_dir : Path = DEFAULT_RESULTS , verbose : bool = True) -> dict :
    manifest = read_csv(manifest_path)
    check_speaker_independence(manifest)
    tag = "_".join([model_name , split , decoding_name(asr.decoding)] + ([f"limit{limit}"] if (limit) else []))
    predictions = transcribe_split(asr , manifest_path , split , limit , batch_size)
    Path(predictions_dir).mkdir(parents = True , exist_ok = True)
    predictions.to_csv(Path(predictions_dir) / f"{tag}.csv" , index = False , encoding = "utf-8")
    return {"tag" : tag , **evaluate_predictions(predictions , Path(results_dir) / tag , manifest , verbose)}

def main() -> None :
    parser = argparse.ArgumentParser(description = "Pipeline ASR end-to-end bahasa Jawa : transkripsi satu split lalu evaluasi WER / CER.")
    parser.add_argument("--checkpoint" , required = True , help = "Folder model hasil training atau id Hugging Face.")
    parser.add_argument("--split" , default = "test" , choices = ["train" , "val" , "test"])
    parser.add_argument("--decoder" , default = "greedy" , choices = ["greedy" , "beam"])
    parser.add_argument("--beam-width" , type = int , default = 50)
    parser.add_argument("--lm" , default = None , help = "KenLM , misalnya lm/train_3gram.bin.")
    parser.add_argument("--unigrams" , default = None , help = "Daftar kata LM , misalnya lm/train_3gram.unigrams.txt.")
    parser.add_argument("--alpha" , type = float , default = None)
    parser.add_argument("--beta" , type = float , default = None)
    parser.add_argument("--batch-size" , type = int , default = 4)
    parser.add_argument("--device" , default = None , help = "cpu / cuda (default otomatis).")
    parser.add_argument("--limit" , type = int , default = None , help = "Hanya N utterance pertama (uji cepat).")
    parser.add_argument("--name" , default = None , help = "Nama model untuk file hasil (default : nama folder checkpoint).")
    args = parser.parse_args()
    asr = Transcriber.from_pretrained(args.checkpoint , None , args.device , predict.build_decoding(args))
    run_pipeline(asr , args.name or Path(args.checkpoint.rstrip("/\\")).name , split = args.split , limit = args.limit , batch_size = args.batch_size)

if (__name__ == "__main__") :
    main()
