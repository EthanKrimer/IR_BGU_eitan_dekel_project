"""Tokenizers shared by the offline build and the online engine.

`tokenize` is the staff tokenizer from Assignment 3 (GCP part). The five fixed
methods must use it: lowercase, RE_WORD, staff stopwords, no stemming. The
English stopword list is hard-coded from nltk 3.6.3 (179 words), the version
the VM's startup script pins; newer nltk releases add 19 contractions.

`tokenize_stem` is our own tokenizer for `search`: same regex, a shorter
stopword list that keeps words that carry meaning in queries (e.g. "history",
"first"), then the Porter stemmer.

`stem` is uncached: the query path (`tokenize_stem`) recomputes every stem, so
nothing is remembered from one query to the next. `stem_cached` memoizes it for
the offline Spark build only (build/build_lib.py), which stems billions of
tokens; it returns exactly the same stems.
"""
import re
from functools import lru_cache

RE_WORD = re.compile(r"""[\#\@\w](['\-]?\w){2,24}""", re.UNICODE)

ENGLISH_STOPWORDS = frozenset([
  'a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an',
  'and', 'any', 'are', 'aren', "aren't", 'as', 'at', 'be', 'because', 'been',
  'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'couldn', "couldn't",
  'd', 'did', 'didn', "didn't", 'do', 'does', 'doesn', "doesn't", 'doing', 'don',
  "don't", 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadn',
  "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven', "haven't", 'having', 'he', 'her',
  'here', 'hers', 'herself', 'him', 'himself', 'his', 'how', 'i', 'if', 'in',
  'into', 'is', 'isn', "isn't", 'it', "it's", 'its', 'itself', 'just', 'll',
  'm', 'ma', 'me', 'mightn', "mightn't", 'more', 'most', 'mustn', "mustn't", 'my',
  'myself', 'needn', "needn't", 'no', 'nor', 'not', 'now', 'o', 'of', 'off',
  'on', 'once', 'only', 'or', 'other', 'our', 'ours', 'ourselves', 'out', 'over',
  'own', 're', 's', 'same', 'shan', "shan't", 'she', "she's", 'should', 'shouldn',
  "shouldn't", "should've", 'so', 'some', 'such', 't', 'than', 'that', "that'll", 'the',
  'their', 'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 'this', 'those',
  'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was', 'wasn',
  "wasn't", 'we', 'were', 'weren', "weren't", 'what', 'when', 'where', 'which', 'while',
  'who', 'whom', 'why', 'will', 'with', 'won', "won't", 'wouldn', "wouldn't", 'y',
  'you', "you'd", "you'll", 'your', "you're", 'yours', 'yourself', 'yourselves', "you've"
])

CORPUS_STOPWORDS = frozenset([
  "category", "references", "also", "external", "links", "may", "first",
  "see", "history", "people", "one", "two", "part", "thumb", "including",
  "second", "following", "many", "however", "would", "became",
])

ALL_STOPWORDS = ENGLISH_STOPWORDS | CORPUS_STOPWORDS

# Corpus stopwords that can carry meaning in a query; kept by tokenize_stem.
_KEEP_FOR_SEARCH = frozenset(["first", "history", "people", "one", "two", "part", "second"])
SEARCH_STOPWORDS = ALL_STOPWORDS - _KEEP_FOR_SEARCH


def tokenize(text):
  """Staff tokenizer: lowercase, RE_WORD tokens, staff stopwords removed."""
  return [m.group() for m in RE_WORD.finditer(text.lower())
          if m.group() not in ALL_STOPWORDS]


_stemmer = None


def stem(token):
  """Porter stem of one token (nltk 3.6.3). Not cached."""
  global _stemmer
  if _stemmer is None:
    from nltk.stem.porter import PorterStemmer
    _stemmer = PorterStemmer()
  return _stemmer.stem(token)


# Offline build only; never used at query time.
stem_cached = lru_cache(maxsize=1 << 20)(stem)


def tokenize_stem(text):
  """Our tokenizer for `search`: RE_WORD, SEARCH_STOPWORDS removed, Porter stem."""
  return [stem(m.group()) for m in RE_WORD.finditer(text.lower())
          if m.group() not in SEARCH_STOPWORDS]
