"""Sum current holdings by owner and noun category without adding retrospective quantities."""

from collections import Counter
import re

from .calculation import Calculation


_FRUIT = frozenset('''apple apricot avocado banana berry blackberry blueberry boysenberry breadfruit cantaloupe
cherry clementine coconut cranberry currant date dragonfruit durian elderberry fig fruit grape grapefruit guava
honeydew jackfruit kiwi kiwifruit kumquat lemon lime lychee mandarin mango melon mulberry nectarine olive orange
papaya passionfruit peach pear persimmon pineapple plantain plum pomegranate pomelo prune quince raspberry satsuma
soursop starfruit strawberry tangerine watermelon'''.split())
_INSTRUMENT = frozenset('''accordion autoharp bagpipe balafon banjo bansuri bassoon bell biwa bongo bouzouki bugle
castanet cello clarinet clavichord concertina conga cornet cymbal didgeridoo djembe drum dulcimer erhu fiddle fife
flute glockenspiel gong guitar guqin guzheng harmonica harp harpsichord horn instrument kalimba kazoo keyboard kora koto lute lyre
mandolin maraca marimba mbira melodica mridangam n'goni nadaswaram oboe ocarina organ oud panpipe pennywhistle
piano piccolo pipa rabab rebec recorder saxophone saz setar shamisen shehnai sitar steelpan synthesizer tabla
tambourine tambura tanpura tar theremin timpani trombone trumpet tuba ukulele vibraphone viola violin xylophone
balalaika bandoneon bodhran celesta chime dulzaina flugelhorn harmonium hurdy-gurdy
metallophone pianoforte qanun sarangi sarod shawm sousaphone viol virginal zither'''.split())
_ANIMAL = frozenset('''aardvark albatross alligator alpaca animal ant anteater antelope ape armadillo axolotl
baboon badger barracuda bat bear beaver bee beetle bird bison boar buffalo butterfly camel canary capybara carp
cat caterpillar catfish cattle chameleon cheetah chicken chimpanzee chinchilla cicada clam cobra cockatoo cockroach
cod condor corgi cougar cow crab crane cricket crocodile crow cuttlefish deer dog dolphin donkey dove dragonfly
duck eagle echidna eel elephant elk emu falcon ferret finch fish flamingo fly fox frog gazelle gecko giraffe goat
goldfish goose gorilla grasshopper groundhog gull hamster hare hawk hedgehog heron hippopotamus horse hummingbird
hyena impala insect jaguar jellyfish kangaroo kingfisher kingsnake koala ladybird ladybug lemur leopard lion lizard
llama lobster lynx macaw mackerel magpie mallard mammal manatee mantis marmot meerkat mole mongoose monkey moose
mosquito moth mouse mule narwhal newt octopus opossum orangutan orca ostrich otter owl ox oyster panda panther
parakeet parrot peacock pelican penguin pig pigeon pony porcupine possum puffin python quail rabbit raccoon rat
raven reindeer reptile rhinoceros robin rooster salamander salmon sardine scorpion seahorse seal shark sheep shrew
shrimp skunk sloth snail snake sparrow spider squid squirrel starfish stingray stork swan tapir tiger toad tortoise
toucan trout tuna turkey turtle vulture walrus wasp weasel whale wolf wombat worm yak zebra'''.split())
_IRREGULAR = {'geese': 'goose', 'mice': 'mouse', 'wolves': 'wolf', 'oxen': 'ox', 'octopi': 'octopus'}
_CLASSES = {'fruits': _FRUIT, 'musical instruments': _INSTRUMENT, 'animals/insects': _ANIMAL,
            'mobiles': {'mobile', 'smartphone', 'phone'}, 'cars': {'car', 'automobile'}}
_QUESTION = re.compile(r'What is the (sum|absolute difference) (?:of|between) (?:the )?(?:total )?number '
                       r'of ([\w /-]{1,48}?) and ([\w /-]{1,48}?) that (I|my [\w-]+) (?:have|has)\?')
_HOLDING = re.compile(r'(I|My [\w-]+) (?:also )?(?:have|has) (\d{1,9}) (.{1,640})')


def _roots(word):
    yield word
    if word in _IRREGULAR:
        yield _IRREGULAR[word]
        return
    if word.endswith('s'):
        yield word[:-1]
    if word.endswith('es'):
        yield word[:-2]
    if word.endswith('ies'):
        yield word[:-3]+'y'
    if word.endswith('zzes'):
        yield word[:-3]


def category(label):
    """Require a unique reading. Unrecognized nouns stay in the unresolved ledger."""
    label = label.lower().strip()
    if label in {'double bass', 'electric bass', 'bass guitar', 'sruti boxes', 'sruti box', 'cor anglais'}:
        return 'musical instruments'
    if label in {'komodo dragon', 'komodo dragons'}:
        return 'animals/insects'
    if ', ' in label:
        kinds = {category(x) for x in label.split(', ')}
        return kinds.pop() if len(kinds) == 1 else None
    if (not label or label.startswith(('model ', 'scale model '))
            or re.search(r'\b(?:toy|stuffed|plush|imitation|artificial|plastic|replica)\b', label)):
        return None
    roots = set(_roots(label.split()[-1]))
    if 'seal' in roots and ' ' in label and not label.startswith(('harbor ', 'harbour ', 'fur ', 'elephant ', 'grey ', 'gray ')):
        return None
    found = {name for name, words in _CLASSES.items() if words & roots}
    if not found and any(w[:i] in _FRUIT and w[i:] in _FRUIT for w in roots for i in range(1, len(w))):
        found.add('fruits')
    return found.pop() if len(found) == 1 else None


def _parse(line):
    entry = _HOLDING.fullmatch(line)
    if not entry:
        raise ValueError('Incomplete holding')
    owner, amount, label = entry.groups()
    # Only a final parenthesis is commentary. Embedded product qualifiers stay in the label.
    aside = re.search(r' \(([^()]+)\)$', label)
    if aside:
        if re.search(r'\b(?:sold|gave away|no longer|except|excluding)\b', aside[1]):
            raise ValueError('Possible additional edit')
        totals = re.findall(r'(?:I am left with|I now have) (\d+)\b', aside[1])
        if (re.search(r'\d', aside[1]) and totals != [amount]) or 'now have' in aside[1] and not totals:
            raise ValueError('Ambiguous retrospective quantity')
        label = label[:aside.start()]
    if not re.fullmatch(r"[\w ,+'()&-]{1,100}", label) or re.search(r'\b(?:and|but|except|plus|minus)\b', label):
        raise ValueError('Expected a single item category')
    return owner.lower(), int(amount), label


def holdings(text):
    if 'number of' not in text or not (' have ' in text or ' has ' in text):
        return None
    queries = list(_QUESTION.finditer(text))
    if len(queries)!=1:
        return None
    query = queries[0]
    op, left, right, owner = query.groups()
    if left==right or left not in _CLASSES or right not in _CLASSES:
        return None
    lines = re.split(r'\.\s+', text[:query.start()].strip().removesuffix('.'))
    if not 1 <= len(lines) <= 500:
        return None
    totals, unknown = Counter(), Counter()
    entries = 0
    for line in lines:
        who, amount, label = _parse(line)
        if who != owner.lower():
            continue
        entries += 1
        if kind := category(label):
            totals[kind] += amount
        else:
            unknown[label] += amount
    if not entries or len(unknown)>40:
        return None
    value = totals[left] + totals[right] if op=='sum' else abs(totals[left] - totals[right])
    facts = {'owner': owner, 'current_entries': entries, 'subtotals': dict(totals),
             'unclassified': dict(unknown), 'operation': op, 'groups': [left, right]}
    return Calculation('current quantities by category', facts, None if unknown else str(value))
