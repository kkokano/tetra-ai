"""AIが取り出した内容を、本人の元の文と照らして確かめる。

AIは「行きたい」を「行った」と読んだり、文にないことを足したりする。
ここでは決まったルールだけで調べ、確かめられないものは覚えない。
"""

from __future__ import annotations

import re
import unicodedata

# 日付が未来でも、予約や準備を済ませたこと自体は行動
FUTURE = re.compile(r"明日|あした|明後日|あさって|来週|来月|来年|今度|これから")
INTENTION = re.compile(
    r"予定(?:がある|を入れている|です|だ|$)|つもり|予約があ(?:る|ります)|"
    r"ことになっている|行きたい|したい|しようと思|行こうと思"
)
DONE = re.compile(r"(?:た|だ|ました|済み|完了)(?:よ|ね|な|んです|んだ|んだよね|んだけど|けど)?$")

# 行動の名前が出ただけでは足りない。文の終わりが「した」ことを示しているかを見る
PERFORMED = re.compile(
    r"(?:た|[んい]だ|[てで]い?(?:る|ます)|済み|完了)(?:よ|ね|な|よね|んです|んだ|んだよね|んだけど|けど|から|ので|し|の|って)?$"
)
NON_EVENT = re.compile(r"(?:なかった|なくなった|ませんでした|だった|たかった|しかった|(?:白|良|よ|うま|まず|辛|寒|暑|高|安|怖|眠|痛|甘|つら|ひど)かった)(?:よ|ね|な|んです|んだ|けど)?$")


def squeeze(text: str) -> str:
    """改行や空白の違いを無視して比べるための形。"""
    return "".join(text.split())


def quoted(text: str, quote: str) -> bool:
    """引用が、本当に元の文にあるか。"""
    return bool(squeeze(quote)) and squeeze(quote) in squeeze(text)


def is_plan(text: str, quote: str) -> bool:
    """これからの予定や希望か。引用が短くても、同じ文の中の表現を見る。"""
    fragment = squeeze(quote).strip("。！？!?")
    if not fragment:
        return False
    sentences = [s for s in re.split(r"[。！？!?]", squeeze(text)) if fragment in s] or [fragment]
    # 同じ言葉を過去と未来の両方で使っていたら、過去の記録を捨てない
    return all(_planned(s, fragment) for s in sentences)


def _planned(sentence: str, fragment: str) -> bool:
    # 「今日は泳いだ、明日は走る」のような文は、該当する節だけを見る
    for part in re.split(r"[、,]", sentence):
        if fragment in part and (FUTURE.search(part) or DONE.search(part)):
            sentence = part
            break
    if re.search(r"(?:予定|つもり)(?:だ|です|である|だった)?$|ことになった$|(?:予定|予約)があるんだ$", sentence):
        return True
    if re.search(r"(?:行きたい|したい|行こう|しよう)と思った$|行くことにした$", sentence):
        return True
    if DONE.search(sentence):
        return False
    return bool(FUTURE.search(sentence) or INTENTION.search(sentence))


def is_schedule(quote: str) -> bool:
    """ただの予定か。「行きたい」「楽しみ」のような気持ちがあれば、本人の言葉として残す。"""
    if re.search(r"たい|好き|嫌い|苦手|楽しみ|大事|大切|興味", quote):
        return False
    return bool(FUTURE.search(quote) or re.search(r"予定|予約|つもり", quote))


FEELING = re.compile(r"た[いくか]|好き|好み|嫌い|苦手|楽し|大事|大切|興味|気に入|飽き|合わせ|やらない|しない|無理|憧れ|はまっ")
OTHERS = re.compile(
    r"^(?:うちの|俺の|僕の|私の)?(?:お?(?:母|父|兄|姉|じい|ばあ|祖母|祖父|弟|妹)(?:さん|ちゃん)?|親|妻|夫|息子|娘|家族|友達|友人|彼女|彼氏|彼|同僚|先輩|後輩|上司|みんな)(?:は|が|も|って)"
)


def is_own_word(quote: str) -> bool:
    """本人の好み、希望、考え、事情か。ほかの人の話、予定、しなかったことの報告は、本人の言葉にしない。"""
    if OTHERS.search(quote) and not re.search(r"俺|僕|私|自分|合わせ", quote[1:]):
        return False
    if is_schedule(quote):
        return False
    return bool(FEELING.search(quote)) or not re.search(r"なかった(?:よ|ね|な|んだ)?[。！]?$", quote)


def is_question(text: str) -> bool:
    """全体が質問や頼みごとだけか。何かを話していなければ、覚えることはない。"""
    sentences = [s for s in re.findall(r"[^。！？!?\n]+[。！？!?]*", text) if s.strip()]
    asking = re.compile(r"[？?]$|(?:教えて|調べて|ください|計算して|って何|とは|何時|かな|ですか|ますか|どう)[。！!]*$")
    return bool(sentences) and all(asking.search(s.strip()) for s in sentences)


def in_question(text: str, quote: str) -> bool:
    """引用した部分が、問いかけの文にしか出てこないか。"""
    fragment = squeeze(quote).strip("。！？!?")
    sources = [s for s in re.findall(r"[^。！？!?]+[。！？!?]*", squeeze(text)) if fragment in s]
    for sentence in sources:
        tail = sentence.rsplit(fragment, 1)[-1]
        if not sentence.rstrip("！!。").endswith(("？", "?")) or "、" in tail:
            return False
    return bool(sources)


def was_done(text: str, quote: str) -> bool:
    """本人がもう実際にしたことか。否定・希望・予定は、したことにしない。"""
    fragment = squeeze(quote).strip("。！？!?、,")
    # 「サウナに行って、ビールを飲んだ」の前半も、文の終わりが「した」なら、したこと
    if re.search(r"(?<!たく)(?<!なく)[てで]$", fragment) and not is_plan(text, quote):
        return any(DONE.search(s) and not NON_EVENT.search(s)
                   for s in re.split(r"[。！？!?]", squeeze(text)) if fragment in s)
    if not PERFORMED.search(fragment) or NON_EVENT.search(fragment) or is_plan(text, quote):
        return False
    # 「参加したい」から「参加した」だけを切り取った場合は、したことにしない
    return bool(re.search(re.escape(fragment) + r"(?!い|かった|ら|なら|としたら)", squeeze(text)))


def topic_words(text: str) -> set[str]:
    """話題を比べるために、漢字やカタカナの続く2文字と、英数字の言葉を取り出す。"""
    text = unicodedata.normalize("NFKC", text).casefold()
    words = set(re.findall(r"[a-z0-9]{2,}", text))
    for term in re.findall(r"[一-龯々ァ-ヴー]{2,}", text):
        words.update(term[i:i + 2] for i in range(len(term) - 1))
    return words
