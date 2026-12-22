import re
import pickle

import regex

class BPETokeniser:
    def __init__(self,
                 vocab : dict[int, bytes],
                 merges: list[tuple[bytes, bytes]],
                 special_tokens: list[str] | None = None):

        self.vocab = vocab.copy()
        self.merges = {merge : i for i, merge in enumerate(merges)}
        self.special_tokens = special_tokens.copy() if special_tokens else special_tokens
        self.inverse_vocab = {token : token_id for token_id, token in vocab.items()}

        if special_tokens:
            for token in special_tokens:
                token = token.encode("utf-8")
                if token not in self.inverse_vocab:
                    self.inverse_vocab[token] = len(self.inverse_vocab)
                    self.vocab[len(self.vocab)] = token

            self.special_tokens.sort(key = lambda x: len(x), reverse = True)

    @classmethod
    def from_file(cls,
                  vocab_filepath: str,
                  merges_filepath: str,
                  special_tokens: list[str] | None = None):

        with open(vocab_filepath, 'rb') as f:
            vocab = pickle.load(f)

        with open(merges_filepath, 'rb') as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def _pre_tokenise(self, text: str):
        # Removing special tokens before pre-tokenisation
        if self.special_tokens:
            escaped_special_tokens = map(re.escape, self.special_tokens)
            docs = re.split(f'({"|".join(escaped_special_tokens)})', text)
        else:
            docs = [text]

        # pre-tokenise
        # regex pattern: github.com/openai/tiktoken/pull/234/files
        pattern = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        # pattern = r"\S+" # to tokenise on whitespace characters

        pre_tokenised_docs = []
        for i in range(len(docs)):
            if i % 2 == 0:
                res_doc = []
                for match in regex.finditer(pattern, docs[i]):
                    word = match.group().encode("utf-8")
                    word = tuple([bytes([char]) for char in word])
                    res_doc.append(word)

                pre_tokenised_docs.append(res_doc)
            else:
                pre_tokenised_docs.append([docs[i].encode("utf-8")])

        return pre_tokenised_docs

    def _get_next_pair(self, pre_token):
        merge_rank, merge_pair = float('inf'), None
        for i in range(len(pre_token) - 1):
            if (pre_token[i], pre_token[i + 1]) in self.merges:
                if self.merges[(pre_token[i], pre_token[i + 1])] < merge_rank:
                    merge_rank = self.merges[(pre_token[i], pre_token[i + 1])]
                    merge_pair = (pre_token[i], pre_token[i + 1])

        return merge_pair

    def encode(self, text: str) -> list[int]:
        pre_tokenised_doc = self._pre_tokenise(text)

        encoded_doc = []
        for i, doc in enumerate(pre_tokenised_doc):
            if i % 2 == 0:
                for pre_token in doc:
                    merge = self._get_next_pair(pre_token)
                    while merge is not None:
                        merge_bytes = merge[0] + merge[1]
                        new_pre_token = []
                        j = 0
                        while j < len(pre_token):
                            if j < len(pre_token) - 1 and pre_token[j] == merge[0] and pre_token[j + 1] == merge[1]:
                                new_pre_token.append(merge_bytes)
                                j += 2
                            else:
                                new_pre_token.append(pre_token[j])
                                j += 1
                        pre_token = new_pre_token
                        merge = self._get_next_pair(pre_token)

                    # TODO: Use extend instead of append
                    for token in pre_token:
                        encoded_doc.append(self.inverse_vocab[token])
            else:
                encoded_doc.append(self.inverse_vocab[doc[0]])

        return encoded_doc

    def encode_iterable(self, iterable):
        for s in iterable:
            for token_id in self.encode(s):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        concat_bytes = b"".join([self.vocab[id] for id in ids])

        return concat_bytes.decode(encoding="utf-8", errors="replace")

if __name__ == '__main__':
    vocab = {0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}
    merges = [(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')]
    special_tokens = ["<|endoftext|>", "<|endoftext|><|endoftext|>"]
    text = "low low low low low <|endoftext|><|endoftext|>low <|endoftext|>"
    bpe = BPETokeniser(vocab, merges, special_tokens)
    print(bpe._pre_tokenise(text))
    print(bpe.encode("the cat ate"))
    print(bpe.decode(bpe.encode("the cat ate")))