import jiwer
import random
import pytest
import pandas as pd
from pathlib import Path
from evaluation.compare_experiments import compare
from evaluation.evaluate import evaluate_predictions , read_csv
from evaluation.normalize import normalize_for_scoring , number_to_words
from evaluation.metrics import align_chars , align_words , cer , corpus_metrics , wer
from evaluation.error_analysis import classify_substitution , word_boundary_errors , word_error_table

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_MANIFEST = PROJECT_ROOT / "derived" / "manifest.csv"
REAL_PREDICTIONS = PROJECT_ROOT / "results" / "predictions" / "baseline_test_greedy.csv"

def test_wer_matches_lecture_example() :
    alignment = align_words("portable phone upstairs last night so" , "portable form of stores last night so")
    assert (alignment.substitutions , alignment.deletions , alignment.insertions) == (2 , 0 , 1)
    assert alignment.error_rate == pytest.approx(0.5)

def test_wer_edge_cases_and_cer_counts_spaces() :
    assert wer("aku arep mangan" , "aku arep mangan") == 0.0
    assert wer("aku arep mangan" , "") == 1.0
    assert wer("aku" , "aku arep mangan") == pytest.approx(2.0)
    assert align_chars("ab cd" , "abcd").ref_length == 5
    assert cer("ab cd" , "abcd") == pytest.approx(0.2)

def test_corpus_level_matches_jiwer() :
    assert corpus_metrics(["a b c d" , "x"] , ["a b c d" , "y"])["wer"] == pytest.approx(1 / 5)
    rng = random.Random(4071)
    words = ["aku" , "sing" , "iku" , "ngono" , "dadi" , "terus" , "nek" , "ya" , "kuwi" , "èndah"]
    refs = [" ".join(rng.choice(words) for (_) in range (rng.randint(1 , 12))) for (_) in range (60)]
    hyps = [" ".join(rng.choice(words) for (_) in range (rng.randint(0 , 12))) for (_) in range (60)]
    summary = corpus_metrics(refs , hyps)
    assert summary["wer"] == pytest.approx(jiwer.wer(refs , hyps))
    assert summary["cer"] == pytest.approx(jiwer.cer(refs , hyps))

def test_alignment_prefers_more_hits_on_ties() :
    alignment = align_words("ketemu panggonan sing durung" , "ketemu ee panggonan durung")
    assert (alignment.hits , alignment.substitutions , alignment.insertions , alignment.deletions) == (3 , 0 , 1 , 1)

def test_normalization_follows_agreement() :
    assert normalize_for_scoring("Kanca-kanca, AKU   arep mangan!") == "kanca kanca aku arep mangan"
    assert normalize_for_scoring("’ndak ngono") == "'ndak ngono"
    assert normalize_for_scoring("Èndhog (rebus)...") == "èndhog rebus"
    assert normalize_for_scoring("koyo L2 sing ngurusi") == "koyo l loro sing ngurusi"
    assert normalize_for_scoring("nomer 08 , regane 1.000") == "nomer nol wolu regane sewu"
    assert normalize_for_scoring(None) == "" and normalize_for_scoring(float("nan")) == ""

@pytest.mark.parametrize(("number" , "expected") , [
    (7 , "pitu") , (11 , "sewelas") , (21 , "selikur") , (22 , "rolikur") , (25 , "selawe") , (31 , "telung puluh siji") ,
    (50 , "seket") , (115 , "satus limalas") , (250 , "rong atus seket") , (1500 , "sewu limang atus") ,
    (2023 , "rong ewu telulikur") , (25000 , "selawe ewu") , (1_000_000 , "sayuta") ,
])
def test_javanese_numbers(number , expected) :
    assert number_to_words(number) == expected

def test_error_analysis_tables() :
    assert classify_substitution("opo" , "apa") == "variasi_ejaan"
    assert classify_substitution("endhog" , "endog") == "variasi_ejaan"
    assert classify_substitution("terus" , "trus") == "mirip_bunyi"
    assert classify_substitution("aku" , "kowe") == "berbeda"
    boundary = word_boundary_errors([align_words("sakwise mangan" , "sak wise mangan") , align_words("sak wise turu" , "sakwise turu")])
    assert set(boundary["type"]) == {"pemisahan" , "penggabungan"}
    table = word_error_table([align_words("aku arep mangan ee" , "aku arep") , align_words("aku mangan sego" , "aku mangan sega")] , {"aku" : 50 , "mangan" : 4}).set_index("word")
    assert (table.loc["mangan" , "n_ref"] , table.loc["mangan" , "hits"] , table.loc["mangan" , "del"]) == (2 , 1 , 1)
    assert table.loc["sego" , "freq_bucket"].startswith("1. OOV")
    assert table.loc["ee" , "token_type"] == "filler"

def test_evaluate_predictions_writes_csv_only(tmp_path) :
    manifest = pd.DataFrame({
        "utterance_id" : ["u1" , "u2" , "u3" , "t1"] ,
        "segment_duration_s" : [2.0 , 2.0 , 3.0 , 2.0] ,
        "transcript_norm" : ["aku arep mangan sego" , "kanca kanca padha teka" , "umurku 22 taun" , "aku arep turu"] ,
        "speaker_id" : ["K3_S01" , "K3_S01" , "K3_S06" , "K3_S09"] ,
        "kelompok" : ["K3" , "K3" , "K3" , "K3"] ,
        "dialek" : ["Arekan" , "Arekan" , "Mataraman" , "Arekan"] ,
        "split" : ["test" , "test" , "test" , "train"] ,
    })
    predictions = pd.DataFrame({"utterance_id" : ["u1" , "u2" , "u3"] , "prediction" : ["aku arep mangan sega" , "kanca kanca padha" , "umurku rolikur taun"]})
    summary = evaluate_predictions(predictions , tmp_path / "run" , manifest , verbose = False)
    assert summary["wer"] == pytest.approx(2 / 11) and summary["jiwer_match"]
    assert sorted(path.name for (path) in ((tmp_path / "run").iterdir())) == ["error_pairs.csv" , "per_factor.csv" , "utterances.csv" , "word_errors.csv"]
    per_factor = read_csv(tmp_path / "run" / "per_factor.csv").set_index(["factor" , "value"])
    assert per_factor.loc[("total" , "semua") , "wer"] == pytest.approx(2 / 11)
    assert per_factor.loc[("dialect_seen" , "tidak ada di train (unseen)") , "wer"] == 0.0
    assert set(read_csv(tmp_path / "run" / "utterances.csv")["example"].dropna()) <= {"terbaik" , "median" , "terburuk"}
    comparison = compare([tmp_path / "run"] , tmp_path / "comparison.csv")
    assert comparison.loc[0 , "wer_K3_S06"] == 0.0

@pytest.mark.skipif(not REAL_PREDICTIONS.is_file() , reason = "CSV prediksi Anggota 3 tidak tersedia")
def test_repository_prediction_csv_matches_jiwer(tmp_path) :
    summary = evaluate_predictions(read_csv(REAL_PREDICTIONS) , tmp_path , read_csv(REAL_MANIFEST) , verbose = False)
    assert (summary["n_utterances"] , summary["n_speakers"]) == (374 , 4)
    assert summary["jiwer_match"]
    assert summary["wer"] == pytest.approx(0.5457 , abs = 1e-4)

@pytest.mark.skipif(not REAL_MANIFEST.is_file() , reason = "derived/manifest.csv tidak tersedia")
def test_raw_and_norm_transcripts_agree_after_scoring_normalization() :
    manifest = read_csv(REAL_MANIFEST)
    assert (manifest["transcript_raw"].map(normalize_for_scoring) == manifest["transcript_norm"].map(normalize_for_scoring)).all()
