"""Üretim sırasında kopyalama eğilimi: bağlamda geçen tokenların puanını ayarlar (K35).

Model her adımda sözlükteki bütün tokenlara bir puan (logit) verir; açgözlü kod çözmede en
yüksek puanlı token yazılır. Buradaki işlem, istemde (talimat ve kaynak cümle) ya da o ana
kadar üretilen çıktıda geçen tokenların puanını küçük bir oranda değiştirir:

    puan > 0 ise   puan / penalty
    puan <= 0 ise  puan * penalty

- penalty = 1: hiçbir şey değişmez.
- penalty < 1 (ör. 0,97): görülen tokenlar öne geçer. Model kaynak cümledeki yazımı korumaya
  biraz daha yatkın olur; emin olmadığı düzeltmeyi yapmaz. Precision artar, recall düşer.
- penalty > 1: tersi; model daha çok değişiklik yapar.

Hesap, transformers ve vLLM'deki `repetition_penalty` ayarıyla aynıdır (Keskar vd. 2019).
Düzeltme görevinde 1'in altındaki değerlerin precision'ı artırdığını Staruch ve Graliński
(2026, arXiv 2610.41698) vLLM ile ölçtü.

Hazır ayardan tek farkı: dolgu ve durma tokenlarına dokunulmaz. Toplu çıkarımda kısa cümleler
soldan dolgu tokenıyla uzatılır ve Mecellem'de dolgu tokenı ile cevabı bitiren token aynıdır
(`<|endoftext|>`). transformers'ın hazır ayarı dolguyu da "görülmüş" sayar; o zaman dolgu alan
satırlarda "cevabı bitir" kararı da kayırılır, sonuç cümlenin hangi grupla işlendiğine bağlı
olur ve tek cümle işleyen demoyla aynı çıkmaz. vLLM cümleleri dolgusuz işlediği için orada bu
sorun yoktur; bu sınıf aynı davranışı toplu çıkarımda verir.

Bu modül torch'u yalnızca çağrı anında kullanır; içe aktarmak model ya da GPU gerektirmez.
"""

from __future__ import annotations

from typing import Any, Iterable


class CopyBias:
    """`model.generate(logits_processor=...)` içine verilen puan ayarlayıcı.

    penalty:    1'den küçükse bağlamdaki tokenlar kayırılır (kopyalama eğilimi).
    untouched:  puanı hiç değiştirilmeyen token kimlikleri (dolgu ve durma tokenları).
    """

    def __init__(self, penalty: float, untouched: Iterable[int] = ()) -> None:
        if not penalty > 0:
            raise ValueError("repetition_penalty sıfırdan büyük olmalı")
        self.penalty = float(penalty)
        self.untouched = sorted(set(untouched))

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        """input_ids: (satır, bağlam uzunluğu) token kimlikleri; scores: (satır, sözlük) puanlar."""
        import torch

        seen = torch.gather(scores, 1, input_ids)  # her satırda, bağlamında geçen tokenların puanı
        seen = torch.where(seen > 0, seen / self.penalty, seen * self.penalty)
        adjusted = scores.scatter(1, input_ids, seen)  # yeni tensör; scores değişmez
        if self.untouched:
            adjusted[:, self.untouched] = scores[:, self.untouched]
        return adjusted
