'''
A script that loops over the environment variables
whose name starts with the substring "ROOT_CI_" and 
checks their values.
The checks are carried out depending on the type of 
variable, inferred from the name: 
 - All variables: hasGoodLen, hasAllowedSubstrings, hasAllowedChars, startsProperly
 - Hashes (name ends with _HASH): isGoodHash
 - Branch names (name ends with _BRANCH_NAME): isGoodBranchName
 - URLs (name ends with _URL): isGoodUrl
 - Decimal numbers (name ends with _DECIMAL): isGoodDecimal

The examples in the function docstrings can be run with:
    python3 -m doctest -v check_ci_env_variables.py
'''
import os
import re
from urllib.parse import urlparse
from sys import exit

MAX_LEN = 256
ALLOWED_DECIMAL_PATTERN = re.compile(r"[0-9]+")
ALLOWED_URL_PATTERN = re.compile(r"^[A-Za-z0-9_/.-]*$")
ALLOWED_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_./-]+")
ALLOWED_HASH_PATTERN = re.compile(r"^[a-f0-9]{40}")
FORBIDDEN_SUBSTRINGS = ("..", "//")
FORBIDDEN_CHARS = set("`$;&|<>(){}[]*?!~'\"\\ \t\r\n#%^")
GITHUB_URL = "https://github.com"

def hasAllowedSubstrings(varName: str, varValue: str) -> bool:
    r'''Reject values containing patterns in FORBIDDEN_SUBSTRINGS (ignoring "https://github.com").

    >>> hasAllowedSubstrings("X", "https://github.com/root-project/root")
    True
    >>> hasAllowedSubstrings("X", "../etc")
    ERROR: Variable X='../etc' contains the forbidden substring "..".
    False
    >>> hasAllowedSubstrings("X", "https://github.com//evil")
    ERROR: Variable X='https://github.com//evil' contains the forbidden substring "//".
    False
    '''
    varValNoGitHubURL = varValue.replace(GITHUB_URL,"")
    for forbiddenSubstring in FORBIDDEN_SUBSTRINGS:
        if forbiddenSubstring in varValNoGitHubURL:
            print(f'ERROR: Variable {varName}={varValue[:80]!r} contains the forbidden substring "{forbiddenSubstring}".')
            return False
    return True

def hasAllowedChars(varName: str, varValue: str) -> bool:
    r'''Reject values containing characters in FORBIDDEN_CHARS or
    non-printable characters.

    >>> hasAllowedChars("X", "v6-32-00-patches")
    True
    >>> hasAllowedChars("X", "master; rm -rf /")
    ERROR: Variable X='master; rm -rf /' contains the forbidden characters ' ' ';'
    False
    >>> hasAllowedChars("X", "1\n::warning::injected")
    ERROR: Variable X='1\n::warning::injected' contains the forbidden characters '\n'
    False
    >>> hasAllowedChars("X", "a\x1bb")
    ERROR: Variable X='a\x1bb' contains the non printable characters.
    False
    '''
    bad = sorted({c for c in varValue if c in FORBIDDEN_CHARS})
    if bad:
        print(f'ERROR: Variable {varName}={varValue[:80]!r} contains the forbidden characters {" ".join(repr(c) for c in bad)}')
        return False
    nonprint = sorted({c for c in varValue if not c.isprintable()})
    if nonprint:
        print(f'ERROR: Variable {varName}={varValue[:80]!r} contains the non printable characters.')
        return False
    return True

def startsProperly(varName: str, varValue: str) -> bool:
    r'''Reject values starting with "-" and "/", which could be read as an option.

    >>> startsProperly("X", "master")
    True
    >>> startsProperly("X", "/foo")
    ERROR: Variable X='/foo' starts with a forbidden character.
    False
    >>> startsProperly("X", "-rf")
    ERROR: Variable X='-rf' starts with a forbidden character.
    False
    >>> startsProperly("X", "--upload-pack=touch")
    ERROR: Variable X='--upload-pack=touch' starts with a forbidden character.
    False
    '''
    if varValue.startswith(("-", "/")):
        print(f'ERROR: Variable {varName}={varValue[:80]!r} starts with a forbidden character.')
        return False
    return True

def hasGoodLen(varName: str, varValue: str) -> bool:
    r'''Reject empty values and values of MAX_LEN characters or more.

    >>> hasGoodLen("X", "master")
    True
    >>> hasGoodLen("X", "")
    ERROR: Variable X is empty.
    False
    >>> hasGoodLen("X", "a" * (MAX_LEN - 1))
    True
    >>> hasGoodLen("X", "a" * MAX_LEN)  # doctest: +ELLIPSIS
    ERROR: Variable value too long X='aaa...'.
    False
    '''
    varValLen = len(varValue)
    if varValLen == 0:
        print(f'ERROR: Variable {varName} is empty.')
        return False
    varValTooLong = varValLen >= MAX_LEN
    if varValTooLong:
        print(f'ERROR: Variable value too long {varName}={varValue[:80]!r}.')
        return False
    return True

def isSane(varName: str, varValue: str) -> bool:
    r'''Run the general checks, stopping at the first failure.

    >>> isSane("X", "master")
    True
    >>> isSane("X", "")
    ERROR: Variable X is empty.
    False
    >>> isSane("X", "$(id)")
    ERROR: Variable X='$(id)' contains the forbidden characters '$' '(' ')'
    False
    >>> isSane("X", "a/../b")
    ERROR: Variable X='a/../b' contains the forbidden substring "..".
    False
    >>> isSane("X", "-rf")
    ERROR: Variable X='-rf' starts with a forbidden character.
    False
    '''
    return hasGoodLen(varName, varValue) and \
           hasAllowedChars(varName, varValue) and \
           hasAllowedSubstrings(varName, varValue) and \
           startsProperly(varName, varValue)

def isGoodBranchName(varName: str, varValue: str) -> bool:
    r'''Accept only what matches the ALLOWED_NAME_PATTERN.

    >>> isGoodBranchName("X_BRANCH_NAME", "v6-32-00-patches")
    True
    >>> isGoodBranchName("X_BRANCH_NAME", "feature/foo")
    True
    >>> isGoodBranchName("X_BRANCH_NAME", "a:b")
    ERROR: Variable X_BRANCH_NAME='a:b' is not a valid branch name.
    False
    >>> isGoodBranchName("X_BRANCH_NAME", "")
    ERROR: Variable X_BRANCH_NAME='' is not a valid branch name.
    False
    '''
    if ALLOWED_NAME_PATTERN.fullmatch(varValue):
        return True
    print(f'ERROR: Variable {varName}={varValue[:80]!r} is not a valid branch name.')
    return False

def isGoodDecimal(varName: str, varValue: str) -> bool:
    r'''Accept only non-empty strings of ASCII digits.

    >>> isGoodDecimal("X_DECIMAL", "12345")
    True
    >>> isGoodDecimal("X_DECIMAL", "12a")
    ERROR: Variable X_DECIMAL='12a' is not a valid decimal number.
    False
    >>> isGoodDecimal("X_DECIMAL", "-1")
    ERROR: Variable X_DECIMAL='-1' is not a valid decimal number.
    False
    >>> isGoodDecimal("X_DECIMAL", "")
    ERROR: Variable X_DECIMAL='' is not a valid decimal number.
    False
    '''
    if ALLOWED_DECIMAL_PATTERN.fullmatch(varValue) and varValue.isdecimal():
        return True
    print(f'ERROR: Variable {varName}={varValue[:80]!r} is not a valid decimal number.')
    return False

def isGoodHash(varName: str, varValue: str) -> bool:
    r'''Accept only strings matching the ALLOWED_HASH_PATTERN.

    >>> isGoodHash("X_HASH", "0123456789abcdef0123456789abcdef01234567")
    True
    >>> isGoodHash("X_HASH", "abc123")
    ERROR: Variable X_HASH='abc123' is not a valid hash.
    False
    >>> isGoodHash("X_HASH", "0123456789ABCDEF0123456789ABCDEF01234567")
    ERROR: Variable X_HASH='0123456789ABCDEF0123456789ABCDEF01234567' is not a valid hash.
    False
    '''
    if ALLOWED_HASH_PATTERN.fullmatch(varValue):
        return True
    print(f'ERROR: Variable {varName}={varValue[:80]!r} is not a valid hash.')
    return False

def isGoodUrl(varName: str, varValue: str) -> bool:
    r'''Accept only GITHUB_URL URLs with a simple path.

    >>> isGoodUrl("X_URL", "https://github.com/root-project/root")
    True
    >>> isGoodUrl("X_URL", "github.com/root-project/root")
    ERROR: Variable X_URL='github.com/root-project/root' is not a valid URL.
    False
    >>> isGoodUrl("X_URL", "http://github.com/root-project/root")
    ERROR: Variable X_URL='http://github.com/root-project/root' is not a valid GitHub URL.
    False
    >>> isGoodUrl("X_URL", "https://github.com.evil.example/x")
    ERROR: Variable X_URL='https://github.com.evil.example/x' is not a valid GitHub URL.
    False
    >>> isGoodUrl("X_URL", "https://x@github.com/a")
    ERROR: Variable X_URL='https://x@github.com/a' is not a valid GitHub URL.
    False
    '''
    parsed = urlparse(varValue)
    if not bool(parsed.scheme and parsed.netloc):
        print(f'ERROR: Variable {varName}={varValue[:80]!r} is not a valid URL.')
        return False
    if parsed.scheme != "https" or parsed.netloc != "github.com" or not ALLOWED_URL_PATTERN.fullmatch(parsed.path):
        print(f'ERROR: Variable {varName}={varValue[:80]!r} is not a valid GitHub URL.')
        return False
    return True

def isGoodEnvironment():
    r'''Check every ROOT_CI_* variable; return 0 if all pass, 1 otherwise.

    The examples set and remove variables in os.environ, then restore
    any ROOT_CI_* variables that were set before.

    >>> saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("ROOT_CI_")}
    >>> isGoodEnvironment()
    ERROR: No ROOT CI environment variable could be found.
    1
    >>> os.environ["ROOT_CI_HEAD_HASH"] = "0123456789abcdef0123456789abcdef01234567"
    >>> isGoodEnvironment()
    0
    >>> os.environ["ROOT_CI_PR_BRANCH_NAME"] = "master; rm -rf /"
    >>> isGoodEnvironment()
    ERROR: Variable ROOT_CI_PR_BRANCH_NAME='master; rm -rf /' contains the forbidden characters ' ' ';'
    1
    >>> os.environ["ROOT_CI_PR_BRANCH_NAME"] = "master"
    >>> os.environ["ROOT_CI_SOMETHING"] = "abc"
    >>> isGoodEnvironment()
    ERROR: Variable ROOT_CI_SOMETHING does not have a supported name.
    1
    >>> for k in [k for k in os.environ if k.startswith("ROOT_CI_")]:
    ...     del os.environ[k]
    >>> os.environ.update(saved)
    '''
    retVal = 0
    checkedVariables = 0
    for varName, varValue in os.environ.items():
        if not varName.startswith("ROOT_CI_"): continue
        checkedVariables+=1
        if not isSane(varName, varValue):
            retVal +=1
            continue

        if varName.endswith("_HASH"):
            if not isGoodHash(varName, varValue):
                retVal +=1
                continue
        elif varName.endswith("_BRANCH_NAME"):
            if not isGoodBranchName(varName, varValue):
                retVal +=1
                continue
        elif varName.endswith("_URL"):
            if not isGoodUrl(varName, varValue):
                retVal +=1
                continue
        elif varName.endswith("_DECIMAL"):
            if not isGoodDecimal(varName, varValue):
                retVal +=1
                continue
        else:
            print(f'ERROR: Variable {varName} does not have a supported name.')
            retVal +=1
            continue
    if checkedVariables == 0:
        print(f'ERROR: No ROOT CI environment variable could be found.')
        retVal +=1
    return 1 if retVal else 0

if __name__ == "__main__":
    exit(isGoodEnvironment())
