# Assignment 1

## Byte-Pair Encoding (BPE) Tokenizer

### Understanding Unicode
1. > What Unicode character does `chr(0)` return?

    `chr(0)` returns the null character (`'\x00'` or `'\0'`).

2. > How does this character’s string representation (`__repr__()`) differ from its printed representation (`__str__()`)?

    * `__repr__()` indicates the raw string with characters enclosed in quotes. It also has escape sequences.
    * `__str__()` is for end users. It removes the quotes and interprets all the escape sequences and renders them accordingly.

    ```python
    >>> 'a'.__repr__()
    "'a'"
    >>> print('a')
    a
    >>> "this is a string with \n new line".__repr__()
    "'this is a string with \\n new line'"
    >>> print("this is a string with \n new line")
    this is a string with
     new line
    ```

3. > What happens when this character occurs in text? It may be helpful to play around with the following in your Python interpreter and see if it matches your expectations:
    ```python
    >>> chr(0)
    '\x00'
    >>> print(chr(0))

    >>> "this is a test" + chr(0) + "string"
    'this is a test\x00string'
    >>> ("this is a test" + chr(0) + "string").__repr__()
    "'this is a test\\x00string'"
    >>> print("this is a test" + chr(0) + "string")
    this is a teststring
    ```

### Unicode Encodings
1. > What are some reasons to prefer training our tokenizer on UTF-8 encoded bytes, rather than UTF-16 or UTF-32? It may be helpful to compare the output of these encodings for various input strings.