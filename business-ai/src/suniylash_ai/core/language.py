"""Rule-based language detection for customer messages (pure Python, no LLM calls).

Customers in Uzbekistan write Uzbek in Latin or Cyrillic script, Russian (often typed in
Latin letters: "skolko stoit?"), English, or Uzbek and Russian mixed in one message.
:func:`detect_language` classifies one message so the assistant can answer in the same
language and script. It only classifies: it never changes or transliterates the text.

How it works
------------
1. Normalize. Every Uzbek apostrophe variant (‘ ’ ʻ ʼ ` ´) becomes ``'``, then Unicode
   NFKC and lowercase. Whitespace-separated chunks that look like a URL, a domain, an
   e-mail or an @mention are dropped, and digits are removed. Words are then taken with
   a letters-only regex, so emoji and punctuation drop out on their own.
2. Script. Each word is Cyrillic or Latin by the majority of its letters, which decides
   the suffix lists and letter clues that apply to it.
3. Score. Each word adds evidence (capped at 1.0 per language per word) to some of
   uz_latn, uz_cyrl, ru and en, trying these in order and stopping at the first match:

   a. Common-word lists: a strong word adds 1.0, a weak (short or ambiguous) word 0.5.
      Russian typed in Latin letters (``privet``, ``skolko``, ``mozhno``) counts as ru.
   b. Uzbek suffix stripping: ``narxini`` -> ``narx`` + ``ini`` matches a strong
      Uzbek word, so inflected forms count without listing each one.
   c. Letter and suffix clues for words no list knows. Uzbek: ``ў қ ғ ҳ``, ``o'``/``g'``,
      ``q`` not followed by ``u``, and suffixes such as ``-mi``, ``-lar``, ``-ni``,
      ``-ga``, ``-dan``, ``-man``, ``-miz``, ``-yapti``, ``-moqchi``. Russian: ``ы``,
      ``щ``, ``ь`` and endings such as ``-ться``, ``-ого``, ``-ые``; in Latin letters
      ``zh``/``kh`` and endings such as ``-tsya``. English: ``w``, ``th`` and endings
      such as ``-tion``. ``ъ`` and ``э`` also occur in Uzbek Cyrillic, so they are not
      Russian clues. Listed words are checked first, so common English words never
      reach the Uzbek suffix clues.

4. Decide. No evidence gives ``unknown``. If two of uz_latn, uz_cyrl and ru each hold a
   large share of the evidence, the message is ``mixed`` (Uzbek-Russian code-switching,
   common in Tashkent). Otherwise the top language wins. Equal scores go to the
   previous reply language, then ``default``, then the language whose words cover more
   letters. Confidence is the top share (for mixed: the two switched languages' share)
   times an evidence factor, so one or two words never give high confidence.
5. Reply language. The detected language; for ``mixed`` the strongest language present;
   for ``unknown`` or low confidence the previous reply language, else ``default``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache


class Language(StrEnum):
    uz_latn = "uz_latn"
    uz_cyrl = "uz_cyrl"
    ru = "ru"
    en = "en"
    mixed = "mixed"
    unknown = "unknown"


# Languages the assistant can reply in, in the fixed order used for scores and ties.
REPLY_LANGUAGES: tuple[Language, ...] = (
    Language.uz_latn,
    Language.uz_cyrl,
    Language.ru,
    Language.en,
)
# Mixing two of these is Uzbek-Russian code-switching and is reported as ``mixed``.
_CODE_SWITCH = frozenset({Language.uz_latn, Language.uz_cyrl, Language.ru})

# --- Thresholds -------------------------------------------------------------------------
# Weight of one listed strong word, and of one weak (short or ambiguous) word or clue.
STRONG = 1.0
WEAK = 0.5
# The evidence factor is total / (total + EVIDENCE_HALF): one strong word (1.0) gives 0.5,
# three give 0.75, ten give 0.91. So a one-word message is never more than 50% confident.
EVIDENCE_HALF = 1.0
# A language counts as present in a mixed message only with at least this share of all
# evidence. 0.25 makes "Salom, dostavka bormi?" (2:1) mixed, while one borrowed Russian
# word in a long Uzbek message (under a quarter of the evidence) does not.
MIXED_MIN_SHARE = 0.25
# ...and with at least this much raw evidence: one strong word or two weak clues. A single
# weak clue (one suffix) is too easy to hit by accident to call a message mixed.
MIXED_MIN_SCORE = 1.0
# Below this confidence the reply language falls back to previous/default. One strong
# word alone gives 0.5 (enough to switch), one weak clue alone 0.33 (not enough).
LOW_CONFIDENCE = 0.4
# Only the first words are scored: plenty to decide, and it bounds the cost of a long paste.
MAX_WORDS = 400
# Longer "words" are pasted junk (no real word is this long), so they are skipped.
MAX_WORD_LENGTH = 40


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# --- Word lists -------------------------------------------------------------------------
# Strong: words that clearly belong to one language. Weak: short or ambiguous words.
# Apostrophes are already normalized to "'" when these are looked up.

UZ_LATN_STRONG = _words(
    """
    salom assalomu assalom asalomu alaykum rahmat raxmat narx narxi narxlari qancha
    qanchadan qanaqa bor bormi yo'q yoq yuq yo'qmi kerak kerakmi kerakli buyurtma
    buyurtmam buyurtmangiz yetkazib yetkazish yetkazasizmi yetkazasiz bugun ertaga
    indinga kecha qayerda qayerdan qayerga qayer iltimos xo'p xop xo'sh aka opa uka
    yaxshi yaxshimi yaxshimisiz qachon qanday qaysi nechta necha nechpul nechi mumkin
    mumkinmi emas qiling bering beraman berasiz olaman olsam olmoqchiman sotib olish
    olib kelib borib manzil manzilingiz raqam raqamingiz hozir hozirda keyin lekin uchun
    bilan menga sizga sizda bizda nima nimaga nega qani endi juda katta kichik yangi
    chegirma mavjud mavjudmi tayyor tayyormi ishlaysiz ishlaysizlar ochiq yopiq soat kun
    dushanba seshanba chorshanba payshanba juma shanba yakshanba to'lov tolov naqd ming
    yarim dona shifokor qabul yozilish navbat tish ko'rik kishi odam taom ovqat palov osh
    choy shirinlik ichimlik kutaman tez uzr kechirasiz xafa shikoyat muammo yordam ayting
    aytingchi bilasizmi bilmayman tushunmadim tushundim mayli bo'ldi boldi bo'ladi boladi
    bo'lsa bolsa bo'lmaydi qilib qilish qilaman qildim keldi kelmadi oldim olmadim hali
    hech hamma faqat yana boshqa savol javob ma'lumot malumot rasm mahsulot o'lcham olcham
    rangi qora qizil ko'k yashil sariq oq uy ish yoki ikki uch to'rt besh olti yetti
    sakkiz bir siz edi edim ekan pul narsa xona
    kel ber ol tur qil ket tush yoz ko'r kor ayt kut ishla to'la tola bo'l bol bul gaplash
    """
)
UZ_LATN_WEAK = _words("ha xa va bu shu men ham biz joy rang ta non aleykum salam voy")

UZ_CYRL_STRONG = _words(
    """
    салом ассалому ассалом алайкум рахмат раҳмат нарх нархи нархлари канча қанча
    қанчадан канчадан қанақа бор борми йўқ йук йок йуқ йўк йўқми керак керакми буюртма
    буюртмам буюртмангиз етказиб етказиш етказасизми етказасиз бугун эртага кеча қаерда
    каерда қаердан қаерга каерга илтимос хўп хоп хуп ака опа ука яхши яхшими яхшимисиз
    қачон качон қандай кандай қайси кайси нечта неча нечпул мумкин мумкинми эмас қилинг
    килинг беринг бераман берасиз оламан олсам олмоқчиман олмокчиман сотиб олиш олиб
    келиб бориб манзил манзилингиз рақам ракам ҳозир хозир кейин лекин учун билан менга
    сизга сизда бизда нима нимага нега қани кани энди жуда катта кичик янги чегирма
    мавжуд тайёр тайёрми ишлайсиз ишлайсизлар очиқ очик ёпиқ соат кун душанба сешанба
    чоршанба пайшанба жума шанба якшанба тўлов толов тулов нақд накд минг ярим дона
    шифокор қабул кабул ёзилиш навбат тиш кўрик курик киши одам таом овқат овкат палов
    ош чой ширинлик ичимлик кутаман тез узр кечирасиз хафа шикоят муаммо ёрдам айтинг
    айтингчи биласизми билмайман тушунмадим майли бўлди булди бўлади булади бўлса булса
    қилиб килиб қилиш килиш хали ҳали ҳеч хеч ҳамма хамма фақат факат яна бошқа бошка
    савол жавоб маълумот малумот расм маҳсулот махсулот ўлчам улчам ранги қора қизил
    кизил уй иш ёки икки уч тўрт турт беш олти бир сиз эди эдим экан пул нарса хона
    кел бер ол тур қил кил кет туш ёз кўр кур айт кут ишла тўла бўл бул гаплаш
    """
)
UZ_CYRL_WEAK = _words("ҳа ха ва бу шу мен ҳам хам биз жой ранг та нон алейкум салам кора")

RU_STRONG = _words(
    """
    здравствуйте здраствуйте здрасте здрасьте привет приветствую добрый доброе доброго
    день вечер утро спасибо спс благодарю сколько скока стоит стоят стоимость цена цену
    цены есть нет доставка доставку доставки доставкой доставляете можно заказ заказа
    заказать заказы закажу хочу хотел хотела хотим когда где как что это эта этот эти
    вас нас вы мы мне меня мой моя моё мое наш ваш ваша пожалуйста пожалуста пжл
    подскажите скажите работаете работает открыты сегодня завтра сейчас адрес нужно нужен
    нужна нужны надо купить оплата оплату оплатить картой наличными наличные наличии
    наличие размер размеры размера какой какая какое какие только или ещё еще уже тоже
    также очень хорошо ладно понял поняла понятно товар товара магазин долго быстро
    курьер срок время записаться запись приём прием врач врачу столик бронь почём почем
    забронировать человек будет будут был была были буду можете может отправить
    отправьте пришлите покажите скидка скидки скидку извините жалоба плохо ужасно
    недоволен недовольна менеджер позвоните перезвоните почему зачем чем кто
    куда откуда там здесь всё все весь всего тысяч тысячи тыс рублей большое для без
    """
)
RU_WEAK = _words("да но я и а в к с на по до от за из тут про")

# Russian typed in Latin letters, as many customers do on a phone.
RU_LATN_STRONG = _words(
    """
    privet zdravstvuyte zdravstvuite zdrastvuyte zdrastvuite zdraste zdrasti dobryy
    dobriy dobry den vecher spasibo spasiba sps skolko skoka stoit stoyat stoimost tsena
    cena tsenu cenu tseny est yest dostavka dostavku dostavki dostavkoy mozhno mojno
    moshno zakaz zakaza zakazat xochu khochu hochu kogda gde kak chto shto eto vas nas vy
    mne menya moy moya nash vash pozhaluysta pojaluysta pozhaluista pojalusta podskazhite
    podskajite skazhite skajite rabotaete rabotayete otkryty segodnya sevodnya zavtra
    seychas sejchas nuzhno nujno nuzhen nujen nado kupit oplata kartoy nalichnymi nalichii
    nalichie kakoy kakaya kakie tolko ili yesli esli uzhe uje tozhe toje ochen khorosho
    xorosho horosho ladno ponyal ponyala ponyatno izvinite plokho ploho pochemu zachem
    kuda tam zdes vse vsyo tysyach tysyachi rubley bolshoe skidka skidki dlya bez budet
    mozhete mojete rabotaet otpravte prishlite pokazhite vremya vremeni chelovek
    """
)
RU_LATN_WEAK = _words("da net ya v na po ot za adres magazin vrach kurer srok bron razmer")

EN_STRONG = _words(
    """
    hello hi hey good morning afternoon evening price prices cost costs how much many
    delivery deliver shipping order orders ordered please pls plz thanks thank thx
    available availability stock the is are you your have has does can could would will
    want need what where when which who why there this that these those it's i'm i'd
    i'll don't can't doesn't with from about today tomorrow now open closed book booking
    appointment table size color colour buy pay payment cash card address send sorry
    problem complaint manager human person help yes sure great nice still also
    just only more any some we our us and or of at be been was were get got know cake
    coffee location hours working work works discount sale free quick fast long minutes
    hour day days week store shop item items product products check wait call number dear
    sir madam not yeah yep nope doctor dentist clinic visit me if it similar popular
    regular particular
    """
)
EN_WEAK = _words("i my to in on no do so up")

# International words that say nothing about the language (and would otherwise trip a
# suffix clue, like "-lar" in "dollar").
NEUTRAL_WORDS = _words(
    """
    ok okay okey oke ок окей оке dollar доллар usd uzs sum сум kg кг km км sm см tort торт
    kafe кафе menyu меню menu taxi taksi такси wifi internet интернет video видео foto
    фото telefon телефон aksiya акция operator оператор
    """
)


def _build_lexicon() -> dict[str, tuple[tuple[Language, float], ...]]:
    lists = (
        (UZ_LATN_STRONG, Language.uz_latn, STRONG),
        (UZ_LATN_WEAK, Language.uz_latn, WEAK),
        (UZ_CYRL_STRONG, Language.uz_cyrl, STRONG),
        (UZ_CYRL_WEAK, Language.uz_cyrl, WEAK),
        (RU_STRONG, Language.ru, STRONG),
        (RU_WEAK, Language.ru, WEAK),
        (RU_LATN_STRONG, Language.ru, STRONG),
        (RU_LATN_WEAK, Language.ru, WEAK),
        (EN_STRONG, Language.en, STRONG),
        (EN_WEAK, Language.en, WEAK),
    )
    lexicon: dict[str, dict[Language, float]] = {}
    for words, language, weight in lists:
        for word in words:
            entry = lexicon.setdefault(word, {})
            entry[language] = max(entry.get(language, 0.0), weight)
    return {word: tuple(entry.items()) for word, entry in lexicon.items()}


_LEXICON = _build_lexicon()

# Uzbek suffixes for stripping back to a listed stem, longest first.
_UZ_LATN_SUFFIXES = (
    "laringiz larimiz larning lardan larni larga larda larim lari lar ingiz imiz ning "
    "dagi gacha dan chi dir siz man miz lik ni ga da mi si im ku li i m "
    "aydi adi di dim dik gan ib sangiz sam sa ish moq yapti yap aman asiz amiz ing ka qa"
).split()
_UZ_CYRL_SUFFIXES = (
    "ларингиз ларимиз ларнинг лардан ларни ларга ларда ларим лари лар ингиз имиз нинг "
    "даги гача дан чи дир сиз ман миз лик ни га да ми си им ку ли и м "
    "айди ади ди дим дик ган иб сангиз сам са иш моқ мок япти яп аман асиз амиз инг ка қа"
).split()
# Dative -ka/-qa (-ка/-қа) only follows a stem ending in k/q (кеч-ка, қишлоқ-қа); the
# check keeps Russian words such as "булка" from looking like an Uzbek stem + suffix.
_SUFFIX_NEEDS_LAST_LETTER = {"ka": "k", "qa": "q", "ка": "к", "қа": "қ"}
_MAX_STRIPS = 3

_LATN_CONSONANTS = frozenset("bcdfghjklmnpqrstvwxyz")
_CYRL_CONSONANTS = frozenset("бвгджзйклмнпрстфхцчшщқғҳ")

# --- Normalization ----------------------------------------------------------------------
_APOSTROPHES = str.maketrans(dict.fromkeys("\u2018\u2019\u02bb\u02bc`\u00b4\u2032\u02b9", "'"))
_EDGE_PUNCTUATION = "\"'.,!?;:()[]{}<>\u00ab\u00bb"
_DOMAIN_RE = re.compile(
    r"[\w-]+(?:\.[\w-]+)*\.(?:uz|ru|com|net|org|io|me|info|biz|shop|store|app|pro|su|kz)"
    r"(?:[/:?#]\S*)?"
)
_DIGITS_RE = re.compile(r"\d+")
# A word: letters, optionally joined by apostrophes (yo'q, ma'lumot); a trailing
# apostrophe after o/g is kept (bog').
_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*(?:(?<=[og])')?")


def _is_link_like(chunk: str) -> bool:
    chunk = chunk.strip(_EDGE_PUNCTUATION)
    if "@" in chunk or "://" in chunk or chunk.startswith("www."):
        return True
    return _DOMAIN_RE.fullmatch(chunk) is not None


def _normalize(text: str) -> list[str]:
    """Return the message's words, lowercased, without links, mentions, digits or emoji."""
    text = unicodedata.normalize("NFKC", text.translate(_APOSTROPHES)).lower()
    text = " ".join(chunk for chunk in text.split() if not _is_link_like(chunk))
    text = _DIGITS_RE.sub(" ", text)
    return _WORD_RE.findall(text)


def _is_cyrillic(char: str) -> bool:
    return "\u0400" <= char <= "\u04ff"


# --- Per-word clues ---------------------------------------------------------------------


def _ends(word: str, suffix: str, *, min_stem: int, before: frozenset[str] | None = None) -> bool:
    """True if ``word`` ends in ``suffix`` after a stem of ``min_stem``+ letters.

    With ``before``, the stem must also end in one of those letters (usually consonants,
    which keeps Russian ``-ami``/``-imi`` endings away from the Uzbek ``-mi`` clue).
    """
    if not word.endswith(suffix):
        return False
    stem = word[: -len(suffix)]
    return len(stem) >= min_stem and (before is None or stem[-1] in before)


def _uzbek_stem(word: str, suffixes: list[str], stems: frozenset[str]) -> bool:
    """True if stripping up to three Uzbek suffixes leaves a strong Uzbek word."""
    candidates = [word]
    for _ in range(_MAX_STRIPS):
        next_candidates = []
        for candidate in candidates:
            for suffix in suffixes:
                if candidate.endswith(suffix) and len(candidate) - len(suffix) >= 2:
                    stem = candidate[: -len(suffix)]
                    needed = _SUFFIX_NEEDS_LAST_LETTER.get(suffix)
                    if needed is not None and stem[-1] != needed:
                        continue
                    if stem in stems:
                        return True
                    next_candidates.append(stem)
        candidates = next_candidates
        if not candidates:
            break
    return False


class _Clues:
    """Evidence from one word, capped at 1.0 per language."""

    def __init__(self) -> None:
        self.scores: dict[Language, float] = {}

    def add(self, language: Language, weight: float) -> None:
        self.scores[language] = min(STRONG, self.scores.get(language, 0.0) + weight)


# Uzbek verb endings, counted only after a consonant: Russian words with the same
# letters have a vowel there ("uvidim", "uragan", "сидим", "ураган").
_UZ_LATN_VERB_ENDINGS = ("adi", "dim", "gan", "ib", "sam")
_UZ_CYRL_VERB_ENDINGS = ("ади", "дим", "ган", "иб", "сам")
_UZ_LATN_STRONG_PARTS = ("yapti", "yapman", "yapsiz", "yapmiz", "moqchi", "ingiz", "ngiz")
_RU_LATN_ENDINGS = ("tsya", "sya", "ogo", "yte", "aet", "ayet", "yut", "nyy", "skiy")
_EN_ENDINGS = ("tion", "sion", "ness", "ly", "ble")
# Uzbek Latin uses q freely (qancha, qayerda); English almost only writes it as "qu".
_Q_NOT_BEFORE_U = re.compile(r"q(?!u)")


def _latin_clues(word: str) -> _Clues:
    clues = _Clues()
    consonants = _LATN_CONSONANTS
    if "o'" in word or "g'" in word or _Q_NOT_BEFORE_U.search(word):
        clues.add(Language.uz_latn, STRONG)
    if any(part in word for part in _UZ_LATN_STRONG_PARTS) or any(
        _ends(word, s, min_stem=2) for s in ("siz", "sizmi", "sizlar")
    ):
        clues.add(Language.uz_latn, STRONG)
    elif (
        _ends(word, "mi", min_stem=2, before=consonants)
        or any(
            _ends(word, s, min_stem=2)
            for s in ("lar", "lari", "larni", "larga", "larda", "lardan", "miz")
        )
        or any(_ends(word, s, min_stem=3, before=consonants) for s in ("ni", "ga", "dan"))
        or _ends(word, "man", min_stem=3, before=frozenset("aiy"))
        or any(_ends(word, s, min_stem=3, before=consonants) for s in _UZ_LATN_VERB_ENDINGS)
        or any(_ends(word, s, min_stem=2) for s in ("aydi", "moq"))
    ):
        clues.add(Language.uz_latn, WEAK)
    if "zh" in word or "shch" in word:
        clues.add(Language.ru, STRONG)
    elif "kh" in word or word.endswith(_RU_LATN_ENDINGS):
        clues.add(Language.ru, WEAK)
    if "w" in word or "th" in word or word.endswith(_EN_ENDINGS):
        clues.add(Language.en, WEAK)
    return clues


_UZ_CYRL_LETTERS = frozenset("ўқғҳ")
_UZ_CYRL_STRONG_PARTS = ("япти", "япман", "япсиз", "япмиз", "моқчи", "мокчи", "ингиз", "нгиз")
# Reflexive verbs and polite imperatives (записаться, подскажите, скиньте): never Uzbek.
_RU_STRONG_ENDINGS = ("ться", "тся", "ите", "йте", "ьте")
# Common Russian adjective, verb and noun endings that Uzbek words do not have.
_RU_ENDINGS = (
    "ого", "его", "ые", "ый", "ая", "ое", "ие", "ешь", "ете", "ют", "ость", "ание", "ение",
    "ть",
)  # fmt: skip


def _cyrillic_clues(word: str) -> _Clues:
    clues = _Clues()
    consonants = _CYRL_CONSONANTS
    if any(char in _UZ_CYRL_LETTERS for char in word):
        clues.add(Language.uz_cyrl, STRONG)
    if any(part in word for part in _UZ_CYRL_STRONG_PARTS) or any(
        _ends(word, s, min_stem=2) for s in ("сиз", "сизми", "сизлар")
    ):
        clues.add(Language.uz_cyrl, STRONG)
    elif (
        _ends(word, "ми", min_stem=2, before=consonants)
        or any(
            _ends(word, s, min_stem=2)
            for s in ("лар", "лари", "ларни", "ларга", "ларда", "лардан", "миз")
        )
        or any(_ends(word, s, min_stem=3, before=consonants) for s in ("ни", "га", "дан"))
        or _ends(word, "ман", min_stem=3, before=frozenset("аий"))
        or any(_ends(word, s, min_stem=3, before=consonants) for s in _UZ_CYRL_VERB_ENDINGS)
        or any(_ends(word, s, min_stem=2) for s in ("айди", "моқ", "мок"))
    ):
        clues.add(Language.uz_cyrl, WEAK)
    if "ы" in word or "щ" in word or word.endswith(_RU_STRONG_ENDINGS):
        clues.add(Language.ru, STRONG)
    elif word.endswith(_RU_ENDINGS) or "ь" in word:
        clues.add(Language.ru, WEAK)
    return clues


@lru_cache(maxsize=8192)
def _word_evidence(word: str) -> tuple[tuple[Language, float], ...]:
    """Evidence one word gives, as (language, weight) pairs."""
    if word in NEUTRAL_WORDS or len(word) > MAX_WORD_LENGTH:
        return ()
    listed = _LEXICON.get(word)
    if listed:
        return listed
    cyrillic = sum(_is_cyrillic(c) for c in word) > len(word) / 2
    if cyrillic:
        if _uzbek_stem(word, _UZ_CYRL_SUFFIXES, UZ_CYRL_STRONG):
            return ((Language.uz_cyrl, STRONG),)
        return tuple(_cyrillic_clues(word).scores.items())
    if _uzbek_stem(word, _UZ_LATN_SUFFIXES, UZ_LATN_STRONG):
        return ((Language.uz_latn, STRONG),)
    return tuple(_latin_clues(word).scores.items())


# --- Public API -------------------------------------------------------------------------


@dataclass(frozen=True)
class Detection:
    """Result of :func:`detect_language`.

    ``scores`` holds each reply language's share of the evidence (summing to 1.0, or all
    0.0 when there was none). ``reply_language`` is never ``mixed`` or ``unknown``.
    """

    language: Language
    confidence: float
    scores: dict[str, float]
    reply_language: Language

    def __post_init__(self) -> None:
        object.__setattr__(self, "language", Language(self.language))
        object.__setattr__(
            self, "reply_language", _require_reply_language("reply_language", self.reply_language)
        )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        object.__setattr__(self, "scores", dict(self.scores))


def _require_reply_language(name: str, value: object) -> Language:
    try:
        language = Language(value)
    except ValueError:
        raise ValueError(f"{name} must be one of {[str(x) for x in REPLY_LANGUAGES]}") from None
    if language not in REPLY_LANGUAGES:
        raise ValueError(f"{name} must be one of {[str(x) for x in REPLY_LANGUAGES]}")
    return language


def detect_language(
    text: str,
    *,
    default: Language = Language.uz_latn,
    previous: Language | None = None,
) -> Detection:
    """Detect the language of one customer message and the language to reply in.

    ``default`` and ``previous`` (the last reply language, if any) must be one of
    uz_latn, uz_cyrl, ru or en; anything else raises ``ValueError``.
    """
    default = _require_reply_language("default", default)
    if previous is not None:
        previous = _require_reply_language("previous", previous)
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    fallback = previous or default

    raw = dict.fromkeys(REPLY_LANGUAGES, 0.0)
    # Letters in the words that voted for each language: how much of the text it covers.
    letters = dict.fromkeys(REPLY_LANGUAGES, 0)
    for word in _normalize(text)[:MAX_WORDS]:
        for language, weight in _word_evidence(word):
            raw[language] += weight
            letters[language] += len(word)

    total = sum(raw.values())
    if total <= 0:
        zero = {language.value: 0.0 for language in REPLY_LANGUAGES}
        return Detection(Language.unknown, 0.0, zero, fallback)

    preference = [lang for lang in (previous, default) if lang is not None]

    def rank(language: Language) -> tuple[float, int, int, int]:
        # Higher score first. Ties go to the conversation's previous reply language, then
        # the tenant's default, then the language whose words cover more letters.
        in_preference = 0 if language in preference else 1
        position = preference.index(language) if language in preference else 0
        return (-raw[language], in_preference, position, -letters[language])

    ranked = sorted(REPLY_LANGUAGES, key=rank)
    shares = {language: raw[language] / total for language in REPLY_LANGUAGES}
    evidence = total / (total + EVIDENCE_HALF)
    switched = [
        language
        for language in ranked
        if language in _CODE_SWITCH
        and shares[language] >= MIXED_MIN_SHARE
        and raw[language] >= MIXED_MIN_SCORE
    ]
    dominant = ranked[0]
    if len(switched) >= 2:
        language = Language.mixed
        confidence = (shares[switched[0]] + shares[switched[1]]) * evidence
    else:
        language = dominant
        confidence = shares[dominant] * evidence

    confidence = round(min(1.0, max(0.0, confidence)), 4)
    reply = dominant if confidence >= LOW_CONFIDENCE else fallback
    scores = {lang.value: round(shares[lang], 4) for lang in REPLY_LANGUAGES}
    return Detection(language, confidence, scores, reply)
