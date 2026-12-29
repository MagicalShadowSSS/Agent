"""Equivalent LMFE trie traversal without repeatedly scanning a Unicode alphabet.

The parser, free-text cache, boundary trie and token allowlists are unchanged.
Only the computation of the intersection at a trie node is rearranged.
"""


def optimize_union_alphabet():
    """Skip redundant Unicode set unions; preserve the exact allowed character set."""
    from lmformatenforcer.characterlevelparser import UnionParser
    if getattr(UnionParser, '_sgmea_alphabet_deduplicated', False):
        return
    def allowed(parser):
        strings = list(dict.fromkeys(p.get_allowed_characters() for p in parser.parsers))
        if not strings:
            return ''
        if len(strings) == 1:
            return strings[0]
        return ''.join(set(''.join(strings)))
    UnionParser.get_allowed_characters = allowed
    UnionParser._sgmea_alphabet_deduplicated = True


def _boundary_cache_key(parser, schema_key):
    """Cache only fixed-schema free-text values, never dynamic object keys."""
    from lmformatenforcer.jsonschemaparser import (
        ListParsingState, ObjectParsingState, StringParsingState)

    stack = getattr(parser, 'object_stack', ())
    if not stack or not isinstance(stack[-1], StringParsingState):
        return None
    value = stack[-1]
    if value.allowed_strings or value.regex_parser or value.seen_closing_quote:
        return None
    path = []
    for state in stack[:-1]:
        if isinstance(state, ObjectParsingState) and not state.is_dictionary:
            path.append(('object', str(state.current_stage),
                         tuple(state.existing_keys), state.current_key))
        elif isinstance(state, ListParsingState):
            path.append(('list', state.stage, state.num_items_seen,
                         state.seen_list_opener, state.seen_list_closer,
                         state.parsed_string, state.min_items, state.max_items))
        else:
            return None
    # The text of a value cannot select another fixed-schema field. The
    # boundary allowlist depends on its length and enclosing JSON state.
    return (schema_key, parser.config.alphabet,
            parser.num_consecutive_whitespaces,
            parser.last_non_whitespace_character == '[',
            len(value.parsed_string), value.min_length, value.max_length,
            value.require_closing_quote, tuple(path))


def optimize_decoder(decoder, boundary_root=None, boundary_cache=None,
                     schema_key=None):
    enforcer = decoder.token_enforcer

    def collect(parser, node, allowed_tokens, shortcut_key):
        allowed_tokens.extend(node.tokens)
        freetext = isinstance(shortcut_key, tuple) and shortcut_key[0] == 'json_freetext'
        if freetext:
            _, cur_len, min_len, max_len = shortcut_key
            cache = enforcer.tokenizer_tree.json_freetext_tokens
            min_remaining = min(cache.max_token_len, max(0, min_len-cur_len))
            max_allowed_len = min(cache.max_token_len, max_len-cur_len)
            allowed_tokens.extend(cache.lookup_allowed_tokens(min_remaining, max_allowed_len))
            # The stock collector computes a full Unicode intersection here,
            # then discards every character except the quotation mark.
            characters = ['"'] if '"' in node.children and '"' in parser.get_allowed_characters() else []
        elif node.children:
            legal = parser.get_allowed_characters()
            # Most interior/boundary nodes have just one or two children.
            # String membership is exact and avoids iterating ~30k characters
            # in Python for each such node. At broad nodes retain set intersection.
            characters = ({c for c in node.children if c in legal}
                          if len(node.children) < len(legal)
                          else set(node.children).intersection(legal))
        else:
            characters = ()
        for character in characters:
            collect(parser.add_character(character), node.children[character], allowed_tokens, None)
        if freetext and boundary_root is not None:
            # Keep complete suffix validation for content + quote + punctuation.
            # Different calls reuse only a proven identical fixed-schema
            # parsing state; cache misses use the original traversal verbatim.
            key = (_boundary_cache_key(parser, schema_key)
                   if boundary_cache is not None else None)
            if key is None:
                collect(parser, boundary_root, allowed_tokens, None)
            else:
                cached = boundary_cache.get(key)
                if cached is None:
                    cached = []
                    collect(parser, boundary_root, cached, None)
                    if len(boundary_cache) >= 2000:
                        boundary_cache.clear()
                    boundary_cache[key] = tuple(cached)
                allowed_tokens.extend(cached)

    enforcer._collect_allowed_tokens = collect
    return decoder


def compact_structural_json(decoder):
    """Forbid leading structural whitespace without altering JSON string text.

    This is optional and experimental. LMFE's global whitespace cap also
    removes spaces *inside* names and questions, which changes their meaning.
    Here the parser state is checked before removing only token-initial JSON
    layout whitespace. All numeric and string-value tokens remain legal.
    """
    from lmformatenforcer.jsonschemaparser import StringParsingState

    enforcer = decoder.token_enforcer
    whitespace_ids = {token for token, value in
                      enforcer.tokenizer_tree.tokens_to_strs.items()
                      if value and value[0].isspace()}
    original_compute = enforcer._compute_allowed_tokens

    def compute(state_tokens, state):
        original_compute(state_tokens, state)
        stack = getattr(state.parser, 'object_stack', ())
        current = stack[-1] if stack else None
        inside_string = (isinstance(current, StringParsingState)
                         and current.seen_opening_quote
                         and not current.seen_closing_quote)
        if not inside_string:
            kept = [token for token in state.allowed_tokens
                    if token not in whitespace_ids]
            if kept:
                state.allowed_tokens = kept

    enforcer._compute_allowed_tokens = compute
    return decoder


def compact_prediction_rows_json(decoder):
    """Compress JSON layout only after the free question has been written.

    The generated question, structured query, and observability text retain
    their original token options. This affects only A-J likelihood-row layout;
    spaces inside every string value remain legal.
    """
    from lmformatenforcer.jsonschemaparser import StringParsingState

    enforcer = decoder.token_enforcer
    whitespace_ids = {token for token, value in
                      enforcer.tokenizer_tree.tokens_to_strs.items()
                      if value and value[0].isspace()}
    original_compute = enforcer._compute_allowed_tokens

    def compute(state_tokens, state):
        original_compute(state_tokens, state)
        stack = getattr(state.parser, 'object_stack', ())
        in_predictions = any(getattr(part, 'current_key', None)
                             == 'candidate_predictions' for part in stack)
        current = stack[-1] if stack else None
        inside_string = (isinstance(current, StringParsingState)
                         and current.seen_opening_quote
                         and not current.seen_closing_quote)
        if in_predictions and not inside_string:
            kept = [token for token in state.allowed_tokens
                    if token not in whitespace_ids]
            if kept:
                state.allowed_tokens = kept

    enforcer._compute_allowed_tokens = compute
    return decoder
