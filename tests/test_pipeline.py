import torch
import pytest
import numpy as np
import pandas as pd
import soundfile as sf
from pathlib import Path
from models import build_model
from preprocessing.text import normalize_transcript
from models.inference import DecodingConfig , Transcriber
from tests.test_model import _save_tiny_checkpoint , _tiny_config
from pipeline.asr_pipeline import PREDICTION_COLUMNS , check_speaker_independence , decoding_name , predict , run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MANIFEST = PROJECT_ROOT / "derived" / "manifest.csv"

@pytest.fixture
def tiny_asr(tmp_path) :
    torch.manual_seed(0)
    model , processor = build_model(_tiny_config(_save_tiny_checkpoint(tmp_path / "tiny")))
    return Transcriber(model , processor , device = "cpu")

@pytest.fixture
def mini_corpus(tmp_path) :
    rows = []
    for (index , (speaker , split , text)) in (enumerate([("K3_S01" , "test" , "Halo rek, kenalna jenengku") , ("K7_S02" , "test" , "aku teka Surabaya umurku 22") , ("K3_S05" , "train" , "aku seneng dolanan")])) :
        path = tmp_path / "audio" / f"{speaker}.wav"
        path.parent.mkdir(parents = True , exist_ok = True)
        sf.write(path , (0.3 * np.sin(2 * np.pi * (220 + 110 * index) * np.arange(48000) / 16000)).astype(np.float32) , 16000)
        rows.append({"utterance_id" : f"{speaker}_a" , "audio_path" : path.as_posix() , "start_time" : 0.0 , "end_time" : 3.0 , "segment_duration_s" : 3.0 , "transcript_norm" : normalize_transcript(text) , "speaker_id" : speaker , "kelompok" : speaker[: 2] , "dialek" : "Arekan" , "split" : split})
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path , index = False , encoding = "utf-8-sig")
    return manifest_path

def test_speaker_leakage_is_rejected() :
    check_speaker_independence(pd.DataFrame({"speaker_id" : ["A" , "B"] , "split" : ["train" , "test"]}))
    with pytest.raises(ValueError , match = "speaker-independent") :
        check_speaker_independence(pd.DataFrame({"speaker_id" : ["A" , "A"] , "split" : ["train" , "test"]}))

def test_decoding_names_follow_prediction_file_convention() :
    assert decoding_name(DecodingConfig()) == "greedy"
    assert decoding_name(DecodingConfig(method = "beam")) == "beam"
    assert decoding_name(DecodingConfig(method = "beam" , lm_path = "lm/train_3gram.bin")) == "beam_train3gram"

def test_pipeline_matches_predict_script(mini_corpus , tiny_asr , tmp_path) :
    summary = run_pipeline(tiny_asr , "tiny" , mini_corpus , "test" , batch_size = 2 , predictions_dir = tmp_path / "pred" , results_dir = tmp_path / "eval" , verbose = False)
    assert summary["tag"] == "tiny_test_greedy" and summary["n_utterances"] == 2
    predictions = pd.read_csv(tmp_path / "pred" / "tiny_test_greedy.csv" , encoding = "utf-8" , keep_default_na = False)
    assert list(predictions.columns) == PREDICTION_COLUMNS
    frame = predict.select_segments(str(mini_corpus) , "test" , None , None)
    expected = [normalize_transcript(text) for (text) in (predict.decode_all(tiny_asr , predict.compute_logits(tiny_asr , frame , 2)))]
    assert predictions["prediction"].tolist() == expected
    assert (tmp_path / "eval" / "tiny_test_greedy" / "per_factor.csv").is_file()

@pytest.mark.skipif(not REAL_MANIFEST.is_file() , reason = "derived/manifest.csv tidak tersedia")
def test_real_corpus_system_test(tiny_asr , tmp_path) :
    manifest = pd.read_csv(REAL_MANIFEST , encoding = "utf-8-sig")
    check_speaker_independence(manifest)
    assert manifest.groupby("split")["speaker_id"].nunique().to_dict() == {"test" : 4 , "train" : 12 , "val" : 4}
    summary = run_pipeline(tiny_asr , "tiny" , REAL_MANIFEST , "test" , limit = 20 , predictions_dir = tmp_path / "pred" , results_dir = tmp_path / "eval" , verbose = False)
    assert summary["tag"] == "tiny_test_greedy_limit20" and summary["n_utterances"] == 20
