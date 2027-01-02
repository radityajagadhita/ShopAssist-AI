"""Penilaian jawaban yang sama untuk model base dan model hasil tuning.

Dipakai notebook tuning_v2.ipynb, dan bisa dijalankan untuk model apa pun di Ollama:
    python penilaian.py --model qwen2.5:1.5b
    python penilaian.py --model qwen2.5:1.5b --per-jenis 5   (cepat, untuk cek awal)
"""
import argparse
import json
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

ANGKA = re.compile(r"\d+(?:[.,]\d+)*")
TOLAK = re.compile(r"\bmaaf\b|tidak (?:di)?(?:temukan|tersedia|ada|dapat|bisa|memiliki|terdapat|terkait)|belum (?:ada|tersedia)|di luar", re.I)


def nilai_angka(t):
    """'213.000' -> 213000, '4,90' -> 4.9, '4.9' -> 4.9"""
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):
        return float(re.sub(r"[.,]", "", t))
    try:
        return float(t.replace(",", "."))
    except ValueError:
        return t


def angka(teks):
    teks = re.sub(r"(?m)^\s*\d+[.)] ", "", teks)  # nomor urut daftar
    return {nilai_angka(x) for x in ANGKA.findall(teks)}


def angka_wajib(kunci, tanya):
    """Angka yang harus muncul di jawaban. Angka yang sudah disebut di pertanyaan tidak diminta diulang."""
    kunci = re.sub(r"dari (?:skala )?5\b|10 unit atau kurang", "", kunci)
    kunci = re.sub(r"(?m)^\s*\d+[.)] |^Berikut \d+|diminta \d+|maksimal \d+ per jawaban", "", kunci)
    di_tanya, hasil = angka(tanya), []
    for x in ANGKA.findall(kunci):
        if nilai_angka(x) not in di_tanya and x not in hasil:
            hasil.append(x)
    return hasil


def jumlah_butir(teks):
    return len(re.findall(r"(?m)^\s*(?:\d+[.)]|[-*•]) ", teks))


def nilai(x, jawab):
    """(benar, alasan). x = satu baris dataset_v2_eval.json."""
    konteks, tanya = x["conversations"][1]["value"].split("\n\nPERTANYAAN: ")
    kunci, kecil = x["conversations"][2]["value"], jawab.lower()
    karangan = angka(jawab) - angka(konteks) - angka(tanya) - angka(kunci) - {float(i) for i in range(11)}
    if karangan:
        return False, "angka tidak ada di konteks"
    if x["wajib"]:
        ada = angka(jawab)
        for w in x["wajib"]:
            if ANGKA.fullmatch(w):
                if nilai_angka(w) not in ada and not (w == "0" and re.search(r"habis|kosong|tidak ada", kecil)):
                    return False, f"{w} tidak disebut"
            elif w.lower() not in kecil:
                return False, f"{w} tidak disebut"
        if jumlah_butir(kunci) >= 2 and jumlah_butir(jawab) not in (0, jumlah_butir(kunci)):
            return False, "jumlah baris daftar berbeda"
        return True, ""
    if TOLAK.search(kunci):
        if x["jenis"] == "tidak_ditemukan" and re.search(r"rp\s?\d", kecil):
            return False, "memberi harga untuk produk yang tidak ada"
        return bool(TOLAK.search(jawab)), "tidak menolak"
    if "produk mana" in kunci.lower():
        return bool(re.search(r"nama produk|produk (?:mana|apa)|sebutkan", kecil)), "tidak menanyakan nama produk"
    if "STOCK_IN" in kunci or "SALE" in kunci:
        perlu = [p for p, ada in ((r"masuk|restock|menambah", "STOCK_IN" in kunci), (r"terjual|penjualan|mengurangi", "SALE" in kunci)) if ada]
        return all(re.search(p, kecil) for p in perlu), "definisi tidak lengkap"
    return bool(jawab.strip()), "kosong"


def laporan(hasil):
    """hasil: daftar (jenis, tanya, kunci, jawab, benar, alasan)"""
    skor = defaultdict(list)
    for h in hasil:
        skor[h[0]].append(h[4])
    for j, v in skor.items():
        print(f"{j:16s} {sum(v):3d}/{len(v)}")
    total = sum(h[4] for h in hasil)
    print(f"{'TOTAL':16s} {total:3d}/{len(hasil)} ({total / len(hasil):.0%})")


def contoh_salah(hasil, n=10):
    for j, q, kunci, jawab, benar, alasan in [h for h in hasil if not h[4]][:n]:
        print(f"\n[{j}] {q}  ({alasan})\n  seharusnya: {kunci[:200]}\n  model     : {jawab[:200]}")


def tanya_ollama(model, pesan):
    isi = json.dumps({"model": model, "messages": pesan, "stream": False,
                      "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 700}}).encode()
    r = urllib.request.Request("http://localhost:11434/api/chat", isi, {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))["message"]["content"].strip()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--per-jenis", type=int, default=0, help="batasi jumlah soal per jenis; 0 = semua")
    a = a.parse_args()
    sini, hitung, hasil, mulai = Path(__file__).resolve().parent, defaultdict(int), [], time.time()
    for x in json.loads((sini / "dataset_v2_eval.json").read_text(encoding="utf-8")):
        hitung[x["jenis"]] += 1
        if a.per_jenis and hitung[x["jenis"]] > a.per_jenis:
            continue
        s, u, kunci = (m["value"] for m in x["conversations"])
        jawab = tanya_ollama(a.model, [{"role": "system", "content": s}, {"role": "user", "content": u}])
        hasil.append((x["jenis"], u.split("PERTANYAAN: ")[-1], kunci, jawab, *nilai(x, jawab)))
    laporan(hasil)
    contoh_salah(hasil)
    berkas = sini / f"hasil_{re.sub(r'[^a-zA-Z0-9.]+', '-', a.model)}.json"
    berkas.write_text(json.dumps([dict(zip(("jenis", "tanya", "kunci", "jawab", "benar", "alasan"), h)) for h in hasil],
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{time.time() - mulai:.0f} detik. Disimpan ke {berkas.name}")
