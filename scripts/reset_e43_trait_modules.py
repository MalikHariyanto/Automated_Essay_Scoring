"""Standalone E43 helper source, embedded in Colab. No project imports or labels."""
import bisect, math, re, unicodedata
from collections import Counter
import numpy as np
import torch
from torch import nn

LANGUAGE_FEATURE_NAMES = ['log_word_count', 'mean_word_length', 'std_word_length',
    'type_token_ratio', 'hapax_ratio', 'mean_sentence_words', 'std_sentence_words', 'adjacent_repeat_ratio']
MECHANICS_FEATURE_NAMES = ['lowercase_sentence_start_ratio', 'uppercase_letter_ratio',
    'allcaps_word_ratio', 'terminal_punctuation_ratio', 'punctuation_per_100_words',
    'repeated_punctuation_per_100_words', 'space_before_punctuation_per_100_words',
    'missing_space_after_punctuation_per_100_words', 'multiple_spaces_per_100_words',
    'unbalanced_brackets_quotes_per_100_words']
SURFACE_FEATURE_NAMES = LANGUAGE_FEATURE_NAMES + MECHANICS_FEATURE_NAMES


def sentence_spans(text):
    """Heuristic character spans, preserving original text; not grammar annotations."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Jawaban harus teks tidak kosong.')
    spans, start = [], 0
    abbreviations = {'dr', 'drs', 'dra', 'prof', 'no', 'dll', 'dsb', 'dst', 's.pd', 'a.n', 's.d'}
    for match in re.finditer(r'[.!?]+[\"”’)]*(?:[ \t]+|\n+)|\n+', text):
        candidate = text[start:match.start()+1].strip()
        last = re.search(r'([\w.]+)\.$', candidate)
        if '\n' not in match.group() and last and (last.group(1).casefold() in abbreviations or re.fullmatch(r'\d+\.', candidate)):
            continue
        end = match.end()
        left, right = start, end
        while left < right and text[left].isspace(): left += 1
        while right > left and text[right-1].isspace(): right -= 1
        if left < right: spans.append((left, right))
        start = end
    left, right = start, len(text)
    while left < right and text[left].isspace(): left += 1
    while right > left and text[right-1].isspace(): right -= 1
    if left < right: spans.append((left, right))
    return spans


def surface_features(text):
    """8 linguistic proxies +10 orthographic indicators, never inferred teacher scores."""
    spans = sentence_spans(text)
    words = re.findall(r'\b\w+\b', text, flags=re.UNICODE)
    folded = [w.casefold() for w in words]
    n = max(1, len(words)); counts = Counter(folded)
    lengths = [len(w) for w in words] or [0]
    per_sentence = [len(re.findall(r'\b\w+\b', text[a:b], flags=re.UNICODE)) for a,b in spans]
    letters = [c for c in text if c.isalpha()]
    starts = [next((c for c in text[a:b] if c.isalpha()), '') for a,b in spans]
    endings = [bool(re.search(r'[.!?][\"”’)]*$', text[a:b])) for a,b in spans]
    punctuation = sum(unicodedata.category(c).startswith('P') for c in text)
    # URL/email/decimal and known abbreviations are not treated as missing-space errors.
    spacing = re.sub(r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+\.\w+', '', text)
    spacing = re.sub(r'\b(?:s\.pd|a\.n|s\.d)\.', '', spacing, flags=re.IGNORECASE)
    missing_space = len(re.findall(r'(?<=[^\W\d_])[,.!?;:](?=[^\W\d_])', spacing, flags=re.UNICODE))
    quote_text = re.sub(r"(?<=\w)[‘’](?=\w)", '', text)
    imbalance = sum(abs(quote_text.count(a)-quote_text.count(b)) for a,b in [('(',')'),('[',']'),('{','}'),('“','”'),('‘','’')]) + quote_text.count('"') % 2
    values = [math.log1p(len(words)), np.mean(lengths), np.std(lengths), len(counts)/n,
        sum(v == 1 for v in counts.values())/n, np.mean(per_sentence), np.std(per_sentence),
        sum(a == b for a,b in zip(folded, folded[1:]))/max(1,len(words)-1),
        sum(c.islower() for c in starts)/len(spans), sum(c.isupper() for c in letters)/max(1,len(letters)),
        sum(w.isupper() and len(w)>1 for w in words)/n, np.mean(endings), punctuation*100/n,
        len(re.findall(r'[.!?,;:]{2,}', text))*100/n, len(re.findall(r'[ \t]+[,.!?;:]', spacing))*100/n,
        missing_space*100/n, len(re.findall(r'[ \t]{2,}', text))*100/n, imbalance*100/n]
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (18,) or not np.isfinite(result).all():
        raise ValueError('Fitur permukaan tidak finite atau dimensi bukan18.')
    return result


def fit_surface_statistics(texts, training):
    if not len(training) or len(set(training)) != len(training):
        raise ValueError('Indeks training scaler harus unik dan tidak kosong.')
    matrix = np.stack([surface_features(texts[int(i)]) for i in training])
    mean = matrix.mean(0, dtype=np.float64).astype(np.float32)
    std = matrix.std(0, dtype=np.float64).astype(np.float32)
    std[std == 0] = 1.
    return mean, std


def token_sentence_ids(text, tokenizer):
    try:
        record = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = list(record['input_ids']), list(record['offset_mapping'])
    except (TypeError, KeyError, NotImplementedError):
        # Preserve the slow tokenizer for ALL encoder inputs. This companion only supplies offsets.
        backend = getattr(tokenizer, '_aes_e43_offsets_backend', None)
        if backend is None:
            try:
                from transformers.convert_slow_tokenizer import convert_slow_tokenizer
                backend = convert_slow_tokenizer(tokenizer)
                added = getattr(tokenizer, 'added_tokens_decoder', {})
                if added: backend.add_tokens([token for _,token in sorted(added.items())])
            except (ValueError, TypeError, ImportError, AttributeError) as error:
                raise ValueError('Tokenizer tidak dapat menyediakan offset. Konversi lokal slow→fast gagal; input encoder belum diubah.') from error
            tokenizer._aes_e43_offsets_backend = backend
        encoded = backend.encode(text, add_special_tokens=False)
        ids, offsets = list(encoded.ids), list(encoded.offsets)
    if not ids or len(ids) != len(offsets) or ids != tokenizer.encode(text, add_special_tokens=False):
        raise ValueError('Offset tokenizer tidak cocok dengan token jawaban.')
    spans = sentence_spans(text); ends = [b for _,b in spans]
    assignment = []
    for a,b in offsets:
        if not (0 <= a <= b <= len(text)):
            raise ValueError('Offset di luar teks asli.')
        assignment.append(min(bisect.bisect_right(ends, a), len(spans)-1))
    # A span with no tokenizer token is omitted; no answer token is dropped.
    used = sorted(set(assignment)); compact = {old:i for i,old in enumerate(used)}
    return ids, [compact[x] for x in assignment], len(used)


def validate_development_offsets(texts, development, tokenizer):
    if not len(development): raise ValueError('Development kosong untuk preflight offset.')
    tokens = 0
    for index in development:
        ids, assignment, count = token_sentence_ids(texts[int(index)], tokenizer)
        if len(ids) != len(assignment) or not count:
            raise ValueError('Pemetaan kalimat tidak lengkap.')
        tokens += len(ids)
    return {'development_checked':len(development), 'answer_tokens_checked':tokens,
            'encoder_tokenizer':type(tokenizer).__name__,
            'offset_mode':'converted_slow_local' if hasattr(tokenizer,'_aes_e43_offsets_backend') else 'native_offsets',
            'answer_id_parity':True}


def answer_structure(details, token_records, width, padding_side, device):
    positions, token_index, sentence_index, essay_index, sentence_lengths = [], [], [], [], []
    token_base = sentence_base = window_base = 0
    for essay,(detail,record) in enumerate(zip(details, token_records)):
        ids, sentence_ids, sentence_count = record
        if len(ids) != detail['content_tokens']:
            raise ValueError('Token layout berbeda dari token jawaban asli.')
        sentence_index.extend(sentence_base+s for s in sentence_ids)
        essay_index.extend([essay]*len(ids)); sentence_lengths.append(sentence_count)
        for window,(start,locs,segments) in enumerate(zip(detail['starts'], detail['answer_positions'], detail['segments'])):
            offset = width-len(segments) if padding_side=='left' else 0
            for j,position in enumerate(locs):
                original = start+j
                if not (original < len(ids) and 0 <= position+offset < width):
                    raise ValueError('Pemetaan token/window tidak sah.')
                positions.append((window_base+window)*width+position+offset)
                token_index.append(token_base+original)
        token_base += len(ids); sentence_base += sentence_count; window_base += len(detail['starts'])
    if len(details) != len(token_records) or not token_base:
        raise ValueError('Layout jawaban kosong/tidak cocok.')
    index = torch.tensor(token_index, dtype=torch.long, device=device)
    counts = torch.bincount(index, minlength=token_base)
    if counts.eq(0).any(): raise ValueError('Ada token jawaban tidak tercakup.')
    return {'positions':torch.tensor(positions,dtype=torch.long,device=device), 'token_index':index,
        'counts':counts, 'sentence_index':torch.tensor(sentence_index,dtype=torch.long,device=device),
        'essay_index':torch.tensor(essay_index,dtype=torch.long,device=device), 'sentence_lengths':sentence_lengths}


def unique_answer_vectors(hidden, structure):
    # Accumulate in float32 even when the shared encoder runs under AMP.
    selected = hidden.reshape(-1,hidden.shape[-1])[structure['positions']].float()
    total = selected.new_zeros((len(structure['counts']),hidden.shape[-1]))
    total = total.index_add(0,structure['token_index'],selected)
    return total/structure['counts'].to(total.dtype).unsqueeze(1)


def average_groups(vectors, mapping, count):
    sums = vectors.new_zeros((count,vectors.shape[-1])).index_add(0,mapping,vectors)
    counts = torch.bincount(mapping,minlength=count)
    if counts.eq(0).any(): raise ValueError('Kelompok pooling tanpa token.')
    return sums/counts.to(vectors.dtype).unsqueeze(1)


class TraitSpecificResiduals(nn.Module):
    def __init__(self):
        super().__init__()
        self.isi_output = nn.Linear(768,64,bias=False)
        self.org_input = nn.Linear(768,64)
        self.org_gru = nn.GRU(64,32,batch_first=True,bidirectional=True)
        self.org_output = nn.Linear(64,64,bias=False)
        self.language = nn.Sequential(nn.Linear(8,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,64,bias=False))
        self.mechanics = nn.Sequential(nn.Linear(10,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,64,bias=False))
        self.dropout = nn.Dropout(.1)
        for layer in (self.isi_output,self.org_output,self.language[-1],self.mechanics[-1]):
            nn.init.zeros_(layer.weight)

    def forward(self, name, hidden, structure, surface, n_essays):
        if name=='isi':
            unique = unique_answer_vectors(hidden,structure)
            pooled = average_groups(unique,structure['essay_index'],n_essays)
            return self.isi_output(self.dropout(pooled))
        if name=='organisasi':
            unique = unique_answer_vectors(hidden,structure)
            total = sum(structure['sentence_lengths'])
            sentences = average_groups(unique,structure['sentence_index'],total)
            # T4 BF16 autocast is not assumed compatible with cuDNN GRU: run only this branch FP32.
            with torch.autocast(device_type=hidden.device.type,enabled=False):
                projected = torch.nn.functional.gelu(self.org_input(sentences.float()))
                sequences = list(projected.split(structure['sentence_lengths']))
                packed = nn.utils.rnn.pack_sequence(sequences,enforce_sorted=False)
                _, terminal = self.org_gru(packed)
                summary = torch.cat([terminal[0],terminal[1]],dim=1)
                return self.org_output(self.dropout(summary))
        if name=='kebahasaan': return self.language(surface[:,:8])
        if name=='mekanik': return self.mechanics(surface[:,8:])
        raise ValueError('Trait tidak dikenal.')

    def report(self):
        return [{'trait':name,'residual_norm':float(layer.weight.detach().float().norm().item())}
                for name,layer in zip(['isi','organisasi','kebahasaan','mekanik'],
                    [self.isi_output,self.org_output,self.language[-1],self.mechanics[-1]])]
