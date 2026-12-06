"""Uç durum doğrulama setini (edge_dev) elle okumak için Excel'de açılan bir tablo üretir.

Neden: edge_dev'in hedefleri kurallarla üretildi. Skoru güvenilir saymadan önce bir insanın
hedeflerin TDK'ye uyduğunu ve üretilen hataların gerçekten hata olduğunu görmesi gerekir.

Tablo kategoriye göre sıralıdır: her kategoride önce hatalı cümleler, sonra dokunulmaz
cümleler (model hiçbir şeyi değiştirmemeli). Değişen ya da dikkat edilecek sözcükler cümle
içinde [köşeli ayraç] ile işaretlenir; cümlelerde köşeli ayraç geçiyorsa ⟦ ⟧ kullanılır. Okuyan kişi iki sütunu "e" ya da "h" ile doldurur.

Dokunulmaz cümlelerde dikkat edilecek yer, veriyi üreten bulucularla yeniden bulunur. Bunun için
Zemberek ve özel ad gövdeleri gerekir; gövdeler veri üretimindeki havuzdan değil, mevcut
eğitim setlerinden çıkarılır. Bu yüzden nadiren bir yer bulunamayabilir; o satırda belirtilir.

Örnek:
    python scripts/edge_reading_sheet.py
    python scripts/edge_reading_sheet.py --out outputs/okuma_edge_dev.csv
"""

from __future__ import annotations

import argparse
import csv
import difflib
import sys
from pathlib import Path

from trgec.config import load_config
from trgec.convert import read_jsonl
from trgec.edgecases import FINDERS, Context, candidate_spans, collect_proper_stems

# Kategori adı ve okurken neye bakılacağı (TDK Yazım Kılavuzu; rapor 05, bölüm 10).
CATEGORY_GUIDE = {
    "kesme_eksik": ("Özel ada gelen ek", "Özel ada gelen çekim eki kesmeyle ayrılır (Ankara'ya). Hatalı biçim küçük harfli ya da ASCII de olabilir (ankaraya, istanbulda). Kurum adlarında kesme yoktur."),
    "kesme_fazla": ("Gereksiz kesme", "Kurum adına, dil adına (Türkçede), yapım ve çokluk ekine (Ankaralı, Türkler) kesme konmaz."),
    "sayi_eki": ("Sayıya gelen ek", "Ek sayının okunuşuna uyar (1990'da, 2023'te, 2'nci). Üleştirme yazıyla yazılır (ikişer)."),
    "kisaltma_eki": ("Kısaltmaya gelen ek", "Ek son harfin okunuşuna uyar: TDK'nin (ke-nin), CHP'yi (pe-yi)."),
    "ki_eki": ("-ki eki", "Sıfat yapan -ki bitişik yazılır (evdeki). Yalnız dünkü, bugünkü, öbürkü uyuma girer."),
    "soru_eki": ("Soru eki", "mı/mi ayrı yazılır ve önceki sözcüğe uyar; sonraki ekler ona bitişir (gelecek misin)."),
    "buyuk_harf": ("Büyük harf", "Özel ad, dil ve millet adı, belirli tarihteki ay adı büyük harfle başlar (29 Ekim). Unvan ve adın ikinci öğesi de: Zeynep Hanım, Van Gölü, Galata Köprüsü, Ankara Üniversitesi (Konya ili, Ayşe teyze küçük)."),
    "alinti_uyum": ("Alıntı kelimede ek uyumu", "Son sesi ince okunan alıntı kelimeler ince ek alır (saate, kontrolü, kalbi)."),
    "yaygin_yanlis": ("Sık yanlış yazılan kelime", "Sözlükteki biçim doğrudur (herkes, yalnız, tabii ki, birdenbire)."),
    "turkce_karakter": ("Türkçe karakter", "ç, ğ, ı, ö, ş, ü yerine ASCII harf yazılmış; bazen bütün cümle, bazen i yerine ı (nedır)."),
    "klavye": ("Klavye hatası", "Komşu tuş, harf düşmesi, harf ikilenmesi ya da iki harfin yer değiştirmesi."),
    "konusma_dili": ("Konuşma dili", "Konuşma biçimi yazıya geçmiş: geliyom, yapcam, bi, napıyorsun."),
    "bitisik_ayri": ("Bitişik ve ayrı yazım", "her şey, bir şey, on beş ayrı yazılır; -ken bitişik yazılır (gelirken)."),
    "ozel_ad_eki": ("Özel ada gelen ekin uyumu", "Ek adın okunuşuna uyar: Mehmet'te, Ankara'da, Berlin'in (Mehmet'de, Ankara'ye yanlış)."),
    "noktalama": ("Noktalama ve boşluk", "İşaret önceki sözcüğe bitişik, sonrasında bir boşluk; soru eki olan cümle soru işaretiyle biter."),
    "cumle_siniri": ("Cümle sınırı", "Cümle noktayla biter, sonraki cümle büyük harfle başlar (koymuşlar. Fiyat)."),
    "bosluk": ("Boşluk hatası", "İki sözcük birleşmiş ya da bir sözcük bölünmüş (merasimsalonu, a meliyat)."),
    # v4 (K32, rapor 08)
    "yardimci_fiil": ("etmek ve olmak birleşikleri", "Ses olayı yoksa ayrı (fark etti, var olan), varsa bitişik (kaybetti, hissetti, kaydoldu)."),
    "de_da": ("Bağlaç de/da ve bulunma eki", "Bağlaç de/da ayrı yazılır (evde de), bulunma eki bitişik (Çanakkale'de, seferde). Cümle olduğu gibi kalmalı."),
    # v4 ek (K32 ek notu, rapor 08 bölüm 7)
    "zamir_dada": ("Zamir + bağlaç de/da", "Bağlaç zamirden ayrı yazılır: ben de geliyorum, o da geldi. Bitişik biçim (bende, oda) başka bir kelimedir; karar bağlamdan verilir."),
    "zamir_dada_es": ("bende, oda, bizde (doğru kullanım)", "Bulunma eki ya da oda adı: kitap bende kalsın, oda çok güzeldi. Cümle olduğu gibi kalmalı."),
    "kesme_cok_ek": ("Özel ada gelen birden çok ek", "Özel ada gelen ekler kesmeyle ayrılır, ek birden çok olsa da: Moğolistan'dadır, Türkiye'deki, Türkiye'mizin."),
    "sosyal_kisaltma": ("Sosyal medya kısaltması", "Kısaltma açık yazılır: slm -> selam, tşk -> teşekkürler, nbr -> ne haber, tmm -> tamam."),
    "konusma_gelecek": ("Gelecek zamanın konuşma dili yazımı", "Gelecek zaman eki -acak/-ecek yazılır: yapacağım (yapıcam, yapacam değil), olacak (olucak, olcak değil)."),
    "konusma_kalip": ("Konuşma dili yazımı (sözcük listesi)", "Sözlükteki biçim doğrudur: burada, değil, deyip, herhalde, falan, merhaba, ne oldu."),
    "bitisik_kalip": ("Ayrı yazılan kalıplar", "Ayrı yazılır: hoş geldin, şu an, ne kadar, ne zaman, her gün, her yer, iyi ki, geçmiş olsun, bir sürü, üst üste."),
    "tabii": ("tabii ve tabi", "Elbette anlamında tabii (iki i); tabi bağlı demektir (kurallara tabi). Karar bağlamdan verilir."),
    "tabi_es": ("tabi (bağlı) doğru kullanım", "vergiye tabi, kurallara tabi olmak: doğru. Cümle olduğu gibi kalmalı."),
}

COLUMNS = [
    "sıra", "id", "kategori", "tür", "neye bak", "hatalı cümle", "doğru cümle", "değişiklik",
    "doğru cümle doğru mu (e/h)", "hata gerçek mi (e/h)", "not / doğrusu",
]


# İşaret çifti: cümlelerde geçmeyen ilk çift kullanılır (organik cümlelerde köşeli ayraç olabiliyor).
MARKERS = (("[", "]"), ("⟦", "⟧"), ("«", "»"))
OPEN, CLOSE = MARKERS[0]


def bracket(tokens: list[str], spans: list[tuple[int, int]]) -> str:
    """Sözcük aralıklarını işaret çiftiyle ([...] ya da ⟦...⟧) işaretleyip cümleyi geri birleştirir."""
    out = list(tokens)
    for start, end in spans:
        if start < end:
            out[start] = OPEN + out[start]
            out[end - 1] = out[end - 1] + CLOSE
    return " ".join(out)


def mark_changes(source: str, target: str) -> tuple[str, str]:
    """Kaynak ve hedefte birbirinden farklı sözcük öbeklerini işaretler."""
    a, b = source.split(), target.split()
    source_spans, target_spans = [], []
    for tag, a_start, a_end, b_start, b_end in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if tag != "equal":
            source_spans.append((a_start, a_end))
            target_spans.append((b_start, b_end))
    return bracket(a, source_spans), bracket(b, target_spans)


def category_of(record: dict) -> str:
    return record["rules"][0] if record["rules"] else record["extra"]["contrast_for"]


def rows_for(records: list[dict], ctx: Context) -> tuple[list[list[str]], int]:
    """Tablo satırları ve dokunulmaz cümlelerden yeri bulunamayanların sayısı."""
    order = {name: k for k, name in enumerate([*FINDERS, "de_da"])}
    records = sorted(records, key=lambda r: (order[category_of(r)], not r["rules"], r["id"]))
    rows, unmarked = [], 0
    for number, record in enumerate(records, start=1):
        category = category_of(record)
        label, guide = CATEGORY_GUIDE[category]
        if record["rules"]:
            source, target = mark_changes(record["source"], record["target"])
            edits = record["extra"].get("edge_edits", [])
            change = " ; ".join(f"{e['after']} → {e['before']}" for e in edits)
            rows.append([str(number), record["id"], label, "hatalı", guide, source, target, change, "", "", ""])
        else:
            spans = candidate_spans(record["target"], category, ctx) if category in FINDERS else []
            tokens = record["target"].split()
            if spans:
                change = "dikkat: " + " ; ".join(" ".join(tokens[s:e]) for s, e in spans)
            else:
                unmarked += 1
                change = "yer bulunamadı: cümlenin tamamına bak"
            rows.append([
                str(number), record["id"], label, "dokunulmaz", guide,
                "(aynı cümle; model hiçbir şeyi değiştirmemeli)", bracket(tokens, spans), change, "", "-", "",
            ])
    return rows, unmarked


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="edge_dev", dest="name")
    parser.add_argument("--out", default="outputs/okuma_edge_dev.csv")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    processed = Path(load_config(args.config)["paths"]["processed"])
    records = read_jsonl(processed / f"{args.name}.jsonl")
    global OPEN, CLOSE
    text = "".join(r["source"] + r["target"] for r in records)
    free = [pair for pair in MARKERS if pair[0] not in text and pair[1] not in text]
    if not free:
        raise SystemExit("Cümlelerde bütün işaret çiftleri geçiyor; işaretleme karışır.")
    OPEN, CLOSE = free[0]

    from trgec.quality import zemberek_aux_lemma, zemberek_predicate_checker, zemberek_verb_info, zemberek_word_checker

    stem_texts = [r["target"] for name in ("gecturk_train_v3", "edge_train_v3") for r in read_jsonl(processed / f"{name}.jsonl")]
    ctx = Context(
        is_word=zemberek_word_checker(), proper_stems=collect_proper_stems(stem_texts),
        is_predicate=zemberek_predicate_checker(), aux_lemma=zemberek_aux_lemma(), verb_info=zemberek_verb_info(),
    )
    rows, unmarked = rows_for(records, ctx)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Noktalı virgül ve BOM: Türkçe Excel dosyayı çift tıklamayla doğru sütunlara ve harflere açar.
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    errors = sum(1 for row in rows if row[3] == "hatalı")
    print(f"{out}: {len(rows)} satır ({errors} hatalı, {len(rows) - errors} dokunulmaz); yeri bulunamayan dokunulmaz: {unmarked}; işaret: {OPEN} {CLOSE}")


if __name__ == "__main__":
    main()
