import Warpdrive.Tier2.Spec

/-! # Decoding PTX text

Text becomes tokens (`lex`), tokens a syntax tree (`module`), and only the tree is given a meaning (`decode`). The
decoder is part of the semantics: it is trusted, and it runs only as compiled code. Two rules keep it from losing
text:

* It is closed under refusal. Text outside the grammar fails the whole module; an instruction it does not model becomes
  `Instr.bad`, which is undefined to reach. A call is one: functions may be declared, but none may have a body here.
* The tree must print as the very tokens it was read from (`Module.check`), so no rule of the grammar can drop or
  misread one. What the lexer itself leaves out is blanks and `//` comments. Which register or parameter a name stands for
  is not part of that comparison.

An operation that only writes registers may be left inexact: the table `registerOps` names those. It is some function of
its operands (`app`) if the decoder can read them all, and arbitrary (`havoc`) otherwise.
Operations in `inert` do nothing in this semantics, and `Tier2.md` says why each may be ignored. -/
namespace Warpdrive.Tier2.Ptx

/-! ## Tokens -/

inductive Tok where
  /-- A directive, an opcode with its modifiers, a name, or a number with its sign. -/
  | word (s : String)
  /-- A string, without its quotes. -/
  | text (s : String)
  | mark (c : Char)
  deriving DecidableEq, Repr, Inhabited

structure Token where
  tok : Tok
  line : Nat
  start : String.Pos
  deriving Inhabited

/-- A line, and what is wrong there. The message goes on with the text of the line. Line 0 stands for the whole module. -/
abbrev Fault := Nat × String

/-- A form feed separates tokens for `ptxas`. Compilers print none, so here it is a token, which only an operand may hold,
and such an operand is `Operand.unread`. A vertical tab, which `ptxas` refuses, is treated alike. -/
def Tok.odd (t : Tok) : Bool := t == .mark '\x0c' || t == .mark '\x0b'

def marks : List Char := [';', ',', '{', '}', '[', ']', '(', ')', '<', '>', '|', '+', '@', '!', ':', '=', '\x0c', '\x0b']

/-- A letter, a digit or an underscore. -/
def plain (c : Char) : Bool := c.isAlphanum || c == '_'

/-- The end of the word that `i` is in. A word may hold `::`, but a single colon ends it: that one ends a label. -/
def wordEnd (text : String) (i : String.Pos) : String.Pos := Id.run do
  let part (c : Char) := plain c || c == '.' || c == '%' || c == '$'
  let mut stop := text.nextWhile part i
  while text.get stop == ':' && text.get (text.next stop) == ':' do
    stop := text.nextWhile part (text.next (text.next stop))
  return stop

/-- In a string `//` starts no comment, and a backslash escapes no quote. A string that holds `//` or a line break is not
modeled. A character that no rule names is refused. -/
def lex (text : String) : Except Fault (Array Token) := do
  let mut out := #[]
  let mut line := 1
  let mut i : String.Pos := 0
  while !text.atEnd i do
    let c := text.get i
    let next := text.next i
    if c.isWhitespace then
      if c == '\n' then line := line + 1
      i := next
    else if c == '/' && text.get next == '/' then i := text.nextUntil (· == '\n') next
    else
      let (tok, stop) ← if c == '"' then
          let stop := text.nextUntil (fun c => c == '"' || c == '\n') next
          let s := text.extract next stop
          if text.get stop != '"' || (s.splitOn "//").length > 1 then throw (line, "cannot read")
          pure (Tok.text s, text.next stop)
        else
          let stop := wordEnd text (if c == '-' && (text.get next).isDigit then next else i)
          if i < stop then pure (Tok.word (text.extract i stop), stop)
          else if marks.contains c then pure (Tok.mark c, next)
          else throw (line, "cannot read")
      out := out.push ⟨tok, line, i⟩
      i := stop
  return out

/-- An identifier (PTX ISA 9.5 §4.4). -/
def identifier (s : String) : Bool :=
  let follow (c : Char) := plain c || c == '$'
  match s.toList with
  | [] => false
  | c :: cs => cs.all follow && (c.isAlpha || ((c == '_' || c == '$' || c == '%') && !cs.isEmpty))

/-- Integer literals of PTX that kernels use. `w` is the width of the context. -/
def literal (w : Nat) (s : String) : Option Nat := do
  let n ← if s.startsWith "0x" then
      let ds := (s.drop 2).toList
      if ds.isEmpty then none else
      (ds.foldlM (init := 0) fun (n : Nat) (c : Char) =>
        if c.isDigit then some (n * 16 + (c.toNat - '0'.toNat))
        else if 'a' ≤ c && c ≤ 'f' then some (n * 16 + (c.toNat - 'a'.toNat + 10))
        else if 'A' ≤ c && c ≤ 'F' then some (n * 16 + (c.toNat - 'A'.toNat + 10)) else none).map Int.ofNat
    else s.toInt?
  guard (-(2 ^ w : Int) < n && n < (2 ^ w : Int))
  -- A leading zero would be octal.
  guard (!((s.startsWith "0" && !s.startsWith "0x" && s.length > 1) || s.startsWith "-0"))
  return (n % (2 ^ w : Int)).toNat

/-- A count, an alignment or a dimension. -/
def number (s : String) : Bool := s.front.isDigit && (literal 32 s).isSome

/-! ## The syntax tree -/

inductive Operand where
  /-- A name or a number. -/
  | atom (s : String)
  /-- `!p` -/
  | not (p : String)
  /-- `d|p` -/
  | alt (d p : String)
  /-- `{x, y}` -/
  | vector (xs : List String)
  /-- `[x]` or `[x+disp]` -/
  | address (x : String) (disp : Option String)
  /-- `[map, {x, y}]` -/
  | tile (map : String) (xs : List String)
  /-- `(x, y)`, the arguments or the result of a call. -/
  | group (xs : List String)
  /-- Text with a form feed. It matches nothing the decoder knows, so from it the decoder can only know less. -/
  | unread (ts : List Tok)
  deriving DecidableEq

/-- `name` or `name<count>`. -/
structure Declared where
  name : String
  count : Option String

/-- `.param .u32 name` or `.param .align 64 .b8 name[128]`. -/
structure Param where
  align : Option String
  type : String
  name : String
  size : Option String

/-- A statement. The braces of a block are statements of their own. -/
inductive Stmt where
  | open
  | close
  | label (l : String)
  | reg (type : String) (names : List Declared)
  /-- A variable that holds an argument or the result of a call. -/
  | param (p : Param)
  | pragma (s : String)
  | loc (file line column : String)
  /-- The guard is the register, and whether a `!` stands before it. -/
  | instr (guard : Option (Bool × String)) (op : String) (args : List Operand)

/-- A statement, where it starts, and its text for messages. -/
structure Line where
  line : Nat
  text : String
  stmt : Stmt

inductive Directive where
  | setting (name : String) (args : List String)
  | file (n path : String) (stamp : List String)
  | pragma (s : String)
  /-- `.extern .shared .align 1024 .b8 name[];` -/
  | shared (align type name : String)
  /-- `.global .align 1 .b8 name[3] = {97, 98, 0};` -/
  | global (align type name size : String) (values : List String)
  /-- A declaration without a body: `.extern .func (.param .b32 result) name (.param .b64 x) .noreturn;` -/
  | func (extern : Bool) (result : Option Param) (name : String) (params : List Param) (noreturn : Bool)

structure Entry where
  visible : Bool
  name : String
  params : List Param
  /-- The directives between the parameters and the body. -/
  after : Array Directive
  /-- Up to and with the brace that closes the entry. -/
  body : Array Line

structure Module where
  /-- The directives ahead of the first entry. Between entries and behind the last there is nothing. -/
  before : Array Directive
  entries : Array Entry

/-! ## Printing -/

def commas (xs : List (List Tok)) : List Tok := (xs.intersperse [.mark ',']).flatten
def words (xs : List String) : List Tok := commas (xs.map ([.word ·]))
/-- `l xs r`, such as `(x, y)`. -/
def around (l : Char) (xs : List Tok) (r : Char) : List Tok := .mark l :: xs ++ [.mark r]

/-- An optional part, with what stands around it. -/
def part (l : List Tok) (x : Option String) (r : List Tok := []) : List Tok := x.elim [] fun x => l ++ .word x :: r

def Operand.print : Operand → List Tok
  | .atom s => [.word s]
  | .not p => [.mark '!', .word p]
  | .alt d p => [.word d, .mark '|', .word p]
  | .vector xs => around '{' (words xs) '}'
  | .address x disp => .mark '[' :: .word x :: part [.mark '+'] disp ++ [.mark ']']
  | .tile map xs => .mark '[' :: .word map :: .mark ',' :: .mark '{' :: words xs ++ [.mark '}', .mark ']']
  | .group xs => around '(' (words xs) ')'
  | .unread ts => ts

def Declared.print (d : Declared) : List Tok := .word d.name :: part [.mark '<'] d.count [.mark '>']

def Param.print (p : Param) : List Tok :=
  .word ".param" :: part [.word ".align"] p.align ++ .word p.type :: .word p.name :: part [.mark '['] p.size [.mark ']']

/-- `(.param .b32 x, .param .b32 y)` -/
def parameters (ps : List Param) : List Tok := around '(' (commas (ps.map Param.print)) ')'

def Stmt.print : Stmt → List Tok
  | .open => [.mark '{']
  | .close => [.mark '}']
  | .label l => [.word l, .mark ':']
  | .reg type names => .word ".reg" :: .word type :: commas (names.map Declared.print) ++ [.mark ';']
  | .param p => p.print ++ [.mark ';']
  | .pragma s => [.word ".pragma", .text s, .mark ';']
  | .loc file line column => [.word ".loc", .word file, .word line, .word column]
  | .instr guard op args =>
    guard.elim [] (fun (neg, p) => .mark '@' :: (if neg then [.mark '!'] else []) ++ [.word p]) ++
      .word op :: commas (args.map Operand.print) ++ [.mark ';']

def Directive.print : Directive → List Tok
  | .setting name args => .word name :: words args
  | .file n path stamp => .word ".file" :: .word n :: .text path :: (if stamp.isEmpty then [] else .mark ',' :: words stamp)
  | .pragma s => [.word ".pragma", .text s, .mark ';']
  | .shared align type name =>
    [.word ".extern", .word ".shared", .word ".align", .word align, .word type, .word name, .mark '[', .mark ']', .mark ';']
  | .global align type name size values =>
    [.word ".global", .word ".align", .word align, .word type, .word name, .mark '[', .word size, .mark ']', .mark '='] ++
      around '{' (words values) '}' ++ [.mark ';']
  | .func extern result name params noreturn =>
    (if extern then [.word ".extern"] else []) ++ .word ".func" :: result.elim [] (parameters [·]) ++ .word name ::
      parameters params ++ (if noreturn then [.word ".noreturn"] else []) ++ [.mark ';']

def directives (ds : Array Directive) : List Tok := ds.toList.flatMap Directive.print

def Module.print (m : Module) : Array Tok :=
  m.entries.foldl (init := (directives m.before).toArray) fun out e =>
    let head : List Tok := (if e.visible then [.word ".visible"] else []) ++ .word ".entry" :: .word e.name ::
      parameters e.params ++ directives e.after ++ [.mark '{']
    e.body.foldl (fun out l => l.stmt.print.foldl .push out) (out ++ head)

/-- Whether the tree holds each token of the text, in order. -/
def Module.check (m : Module) (ts : Array Token) : Except Fault Unit :=
  let out := m.print
  if out == ts.map (·.tok) then .ok () else
  .error (((ts.zip out).find? fun (t, o) => t.tok != o).elim 0 (·.1.line), "the syntax tree does not print as the text of")

/-! ## The grammar -/

structure Cursor where
  ahead : List Token
  /-- The token read last. -/
  last : Token := default

abbrev Read := StateT Cursor (Except Fault)

def peek : Read (Option Token) := return (← get).ahead.head?

def next : Read Tok := do
  let t :: ahead := (← get).ahead | throw (0, "the entry is not closed")
  set { ahead, last := t : Cursor }
  return t.tok

/-- Refuse the token read last. -/
def refuse {α : Type} (why := "cannot read") : Read α := do throw ((← get).last.line, why)

def sees (t : Tok) : Read Bool := return (← peek).any (·.tok == t)
def expect (t : Tok) : Read Unit := do if (← next) != t then refuse
def accept (t : Tok) : Read Bool := do if ← sees t then next *> pure true else pure false

def word (ok : String → Bool) : Read String := do
  let .word s ← next | refuse
  if ok s then return s else refuse

/-- One modifier, such as `.b32`. In `.b32.func` `ptxas` would see two. -/
def type : Read String := word fun s => s.front == '.' && (s.drop 1).all plain

/-- One or more, with commas between them. -/
def list {α : Type} (item : Read α) : Read (List α) := do
  let mut out := #[← item]
  while ← accept (.mark ',') do out := out.push (← item)
  return out.toList

def string : Read String := do
  let .text s ← next | refuse
  return s

/-- The rest of a `.pragma "...";` with one string. -/
def pragma : Read String := do
  let s ← string
  expect (.mark ';')
  return s

/-- `x, y}`, or another bracket at the end. -/
def closing (r : Char) : List Tok → Option (List String)
  | [.word x, t] => if t == .mark r then some [x] else none
  | .word x :: .mark ',' :: ts => (closing r ts).map (x :: ·)
  | _ => none

def Operand.read : List Tok → Option Operand
  | [.word s] => some (.atom s)
  | [.mark '!', .word p] => some (.not p)
  | [.word d, .mark '|', .word p] => some (.alt d p)
  | .mark '{' :: ts => (closing '}' ts).map .vector
  | .mark '(' :: ts => (closing ')' ts).map .group
  | [.mark '[', .word x, .mark ']'] => some (.address x none)
  | [.mark '[', .word x, .mark '+', .word d, .mark ']'] => some (.address x (some d))
  | .mark '[' :: .word map :: .mark ',' :: .mark '{' :: ts => do
    guard (ts.getLast? == some (.mark ']'))
    return .tile map (← closing '}' ts.dropLast)
  | _ => none

/-- A name or a number, with a suffix like that of `%tid.x`. -/
def simple (s : String) : Bool :=
  match s.splitOn "." with
  | [] => false
  | x :: suffix => (identifier x || x == "_" || x.front.isDigit || x.front == '-') && !x.contains ':' && suffix.all (·.all plain)

/-- The tokens up to a comma outside of brackets, or up to the `;`. Only a call has parentheses. -/
def operand (call : Bool) : Read Operand := do
  let mut ts := #[]
  let mut depth := 0
  while !((← sees (.mark ';')) || (depth == 0 && (← sees (.mark ',')))) do
    let t ← next
    match t with
    | .mark '(' => if call then depth := depth + 1 else refuse
    | .mark '{' | .mark '[' => depth := depth + 1
    | .mark '}' | .mark ']' | .mark ')' => depth := depth - 1
    | .word s => if !simple s then refuse
    | _ => pure ()
    ts := ts.push t
  match Operand.read ts.toList with
  | some a => return a
  | none => if ts.any Tok.odd then return .unread ts.toList else refuse

def instruction (guard : Option (Bool × String)) (op : String) : Read Stmt := do
  if !op.front.isLower then refuse
  -- `ptxas` takes `bar.sync .aligned` and `add.s32%r1, ...`. Read as they stand, they would lose a modifier or an operand.
  let modifier := match (← get).ahead.find? (!·.tok.odd) with
    | some { tok := .word s, .. } => s.front == '.' || s.front == ':'
    | some { tok := .mark ':', .. } => true
    | _ => false
  if modifier || !plain op.back || !op.all (fun c => plain c || c == '.' || c == ':') then
    refuse "cannot tell the opcode from the operands of"
  let args ← if ← sees (.mark ';') then pure [] else list (operand (op == "call" || op.startsWith "call."))
  expect (.mark ';')
  return .instr guard op args

def shmem : String := "__dynamic_shmem__0"

/-- A name that the module declares outside of the entries' bodies, or a parameter of an entry. It may not take one that the decoder reads by itself. -/
def outer : Read String := do
  let x ← word fun _ => true
  if x.any (· == '%') || x == shmem then refuse "takes the name of a register or of the SMEM window:"
  if identifier x then return x else refuse

def param : Read Param := do
  expect (.word ".param")
  let align ← if ← accept (.word ".align") then some <$> word number else pure none
  let type ← type
  let name ← outer
  if !(← accept (.mark '[')) then return ⟨align, type, name, none⟩
  let size ← word number
  expect (.mark ']')
  return ⟨align, type, name, some size⟩

def declared : Read Declared := do
  let name ← word identifier
  if !(← accept (.mark '<')) then return ⟨name, none⟩
  let count ← word number
  expect (.mark '>')
  return ⟨name, some count⟩

/-- `(.param .b32 x, .param .b32 y)` -/
def parameterList : Read (List Param) := do
  expect (.mark '(')
  if ← accept (.mark ')') then return []
  let params ← list param
  expect (.mark ')')
  return params

/-- Anything else, such as `.shared`, may declare a name. As an unmodeled instruction it would pass where no lane reaches it,
and the name would be lost. -/
def statement : Read Stmt := do
  if ← sees (.word ".param") then
    let p ← param
    expect (.mark ';')
    return .param p
  match ← next with
  | .mark '{' => return .open
  | .mark '}' => return .close
  | .mark '@' =>
    let neg ← accept (.mark '!')
    let p ← word identifier
    instruction (some (neg, p)) (← word fun _ => true)
  | .word ".reg" =>
    let type ← type
    let names ← list declared
    expect (.mark ';')
    return .reg type names
  | .word ".pragma" => return .pragma (← pragma)
  | .word ".loc" => return .loc (← word number) (← word number) (← word number)
  | .word w =>
    if !(← sees (.mark ':')) then return ← instruction none w
    if !identifier w then refuse
    expect (.mark ':')
    return .label w
  | _ => refuse

/-- Whether an entry starts here. -/
def atEntry : Read Bool := return (← sees (.word ".visible")) || (← sees (.word ".entry"))

/-- The statements up to the end of the entry, behind which only another entry may stand, on a line of its own. A statement ends its line, except in a
block that starts on the same line, as inline assembly prints it. No compiler prints other lines, and a reader of the
module may overlook what they hold. -/
def body (text : String) : Read (Array Line) := do
  let mut out := #[]
  -- The lines on which the blocks around the statement start, innermost first.
  let mut blocks := []
  let mut done := false
  while !done do
    let first := (← peek).getD default
    let stmt ← statement
    match stmt, blocks with
    | .open, _ => blocks := first.line :: blocks
    | .close, _ :: rest => blocks := rest
    | .close, [] => done := true
    | _, _ => pure ()
    let last := (← get).last
    out := out.push { line := first.line, text := (text.extract first.start last.start).trim, stmt }
    if let some t := ← peek then
      if done && !(← atEntry) then throw (t.line, "text after the entry:")
      if t.line == last.line && blocks.head? != some t.line then throw (t.line, "cannot read")
  return out

/-- The directives with a list of plain words or numbers. -/
def settings : List String := [".target", ".address_size", ".reqntid", ".maxntid", ".minnctapersm", ".maxnreg"]

/-- The rest of a function's declaration. `parse` has refused the ones with a body. -/
def prototype (extern : Bool) : Read Directive := do
  let result ← if ← sees (.mark '(') then
      let [p] ← parameterList | refuse
      pure (some p)
    else pure none
  let name ← outer
  let params ← parameterList
  let noreturn ← accept (.word ".noreturn")
  expect (.mark ';')
  return .func extern result name params noreturn

/-- What may stand around the head of the entry. -/
def directive : Read Directive := do
  match ← next with
  | .word ".version" => return .setting ".version" [← word (·.all fun c => c.isDigit || c == '.')]
  | .word ".file" =>
    let n ← word number
    let path ← string
    return .file n path (← if ← accept (.mark ',') then list (word String.isNat) else pure [])
  | .word ".pragma" => return .pragma (← pragma)
  | .word ".func" => prototype false
  -- The operand of an instruction cannot name what is in it, so nothing that the semantics speaks about can depend on it.
  | .word ".global" =>
    expect (.word ".align")
    let align ← word number
    let type ← type
    let name ← outer
    expect (.mark '[')
    let size ← word number
    expect (.mark ']'); expect (.mark '='); expect (.mark '{')
    let values ← list (word fun s => (literal 64 s).isSome)
    expect (.mark '}'); expect (.mark ';')
    return .global align type name size values
  | .word ".extern" =>
    if ← accept (.word ".func") then return ← prototype true
    expect (.word ".shared"); expect (.word ".align")
    let align ← word number
    let type ← type
    let name ← word identifier
    expect (.mark '['); expect (.mark ']'); expect (.mark ';')
    return .shared align type name
  | .word d => if settings.contains d then return .setting d (← list (word (·.all plain))) else refuse
  | .mark '{' | .mark '}' => refuse "a brace ahead of the entry's body:"
  | _ => refuse

def entry (text : String) : Read Entry := do
  let visible ← accept (.word ".visible")
  expect (.word ".entry")
  let name ← outer
  let params ← parameterList
  let mut after := #[]
  while !(← sees (.mark '{')) do after := after.push (← directive)
  expect (.mark '{')
  -- On the entry's own line, as in `{ ret; }`, a body is easy to overlook, and no compiler prints one there.
  if (← peek).any (·.line == (← get).last.line) then refuse "a brace ahead of the entry's body:"
  return { visible, name, params, after, body := ← body text }

def module (text : String) : Read Module := do
  let mut before := #[]
  while !(← atEntry) do before := before.push (← directive)
  let mut entries := #[← entry text]
  while (← peek).isSome do entries := entries.push (← entry text)
  return { before, entries }

/-- Whether the function whose `.func` is ahead of these tokens has a body. -/
def defined (ts : List Token) : Bool :=
  (ts.find? fun t => t.tok == .mark ';' || t.tok == .mark '{').all (·.tok == .mark '{')

/-- The syntax of the module, which holds all of its text but the comments. `one`: it must have a single entry. -/
def parse (text : String) (one : Bool := false) : Except Fault Module := do
  -- `ptxas` stops at a NUL.
  if text.any (· == '\x00') then throw (0, "a NUL character")
  if (text.splitOn "/*").length > 1 then throw (0, "block comments are not modeled")
  let ts ← lex text
  for (t, i) in ts.zipIdx do
    if t.tok == .word ".func" && defined (ts.extract (i + 1)).toList then throw (t.line, "functions are not modeled:")
  -- `ptxas` takes a second `.reqntid` or window. The grammar has no place for some of these, but here the message is plain.
  let all := (ts.map (·.tok)).filter (!·.odd)
  let once (name : String) (n : Nat) : Except Fault Unit :=
    if n == 1 then pure () else throw (0, s!"expected one {name}, not {n}")
  if one then once ".entry" (all.count (.word ".entry"))
  once ".extern.shared" ((all.zip (all.extract 1)).count (.word ".extern", .word ".shared"))
  let m ← (module text).run' { ahead := ts.toList }
  let named (d : String) (ds : Array Directive) := ds.countP fun | .setting name _ => name == d | _ => false
  for e in m.entries do
    once ".reqntid" (named ".reqntid" (m.before ++ e.after))
    if named ".maxntid" (m.before ++ e.after) > 1 then throw (0, "expected at most one .maxntid")
  m.check ts
  return m

/-! ## Registers

Every register of the module, of any type, gets its own number. `Module.check` compares spellings and says nothing about
what a name stands for. That is decided here, by the rules `ptxas` was seen to follow: the innermost block that declares
a name has it, and a name that ends in digits may be a register of a range `a<4>`, in which `ptxas` reads the digits as a
number. -/

structure Names where
  locals : List (String × Nat) := []
  /-- The parameters of the entry. -/
  params : List String := []
  /-- The entry's register files, and the bits of a register in each. -/
  widths : List (String × Nat) := []

/-- The digits a name ends in. -/
def digits (s : String) : String := s.takeRightWhile Char.isDigit

/-- To `ptxas`, `a02` and `a4294967298` are register `a2` of a range `a<4>`. -/
def twisted (s : String) : Bool := let ds := digits s; (ds.length > 1 && ds.startsWith "0") || ds.length > 9

def files : List (String × Nat) :=
  [("%rd", 0), ("%rs", 1), ("%rq", 2), ("%fd", 3), ("%r", 4), ("%p", 5), ("%f", 6), ("%h", 7), ("%b", 8)]

def Names.find (n : Names) (s : String) : Option Nat :=
  if let some r := n.locals.lookup s then some r else
  files.findSome? fun (pre, i) => do
    guard (s.startsWith pre)
    let ds := s.drop pre.length
    guard (!ds.isEmpty && ds.all Char.isDigit && !twisted s)
    return 16 * (← ds.toNat?) + i

/-- Whether `s` is some `a` with digits behind it, and a register `a0` is in scope. Then a range `a<4>` may be, and `s` one
of its registers. -/
def Names.ranged (n : Names) (s : String) : Bool :=
  let ds := digits s
  !ds.isEmpty && (n.locals.lookup (s.dropRight ds.length ++ "0")).isSome

def Names.reg (n : Names) : Operand → Option Nat
  | .atom s => n.find s
  | _ => none

/-- The declared bits of a register of the entry. Those of a nested block's registers are not kept. -/
def Names.bits (n : Names) : Operand → Option Nat
  | .atom s => do guard (n.locals.lookup s).isNone; n.widths.lookup (s.dropRight (digits s).length)
  | _ => none

/-- Predicates, and any register of a nested block. -/
def Names.isPred (n : Names) (a : Operand) : Bool := (n.reg a).any fun r => r % 16 == 5 || r % 16 == 15

/-- Destinations: `r`, `r|p`, `{r, r}`; `_` discards. -/
def Names.dests (n : Names) (a : Operand) : Option (List Nat) := do
  let names ← match a with
    | .atom r => some [r]
    | .alt r p => some [r, p]
    | .vector rs => some rs
    | _ => none
  (names.filter (· != "_")).mapM n.find

def Names.src (n : Names) (w : Nat) : Operand → Option Src
  | .atom s =>
    if s == shmem then some .base
    else if let some r := n.find s then some (.reg r)
    else (literal w s).map .imm
  | _ => none

def Names.addr (n : Names) : Operand → Option Addr
  | .address r none => return ⟨← n.src 32 (.atom r), 0⟩
  | .address r (some d) => return ⟨← n.src 32 (.atom r), ← literal 32 d⟩
  | _ => none

/-! ## Instructions -/

/-- Operations that write their first operand and nothing else. Their results may be left arbitrary. `shfl` and `vote`
are not among them: the lanes of a warp meet there. -/
def registerOps : List String := ["abs", "add", "addc", "and", "bfe", "bfi", "bfind", "bmsk", "brev", "clz", "cnot", "copysign",
  "cos", "cvt", "cvta", "div", "dp2a", "dp4a", "ex2", "fma", "lg2", "lop3", "mad", "madc", "max", "min", "mov", "mul",
  "mul24", "neg", "not", "or", "popc", "prmt", "rcp", "rem", "rsqrt", "sad", "selp", "set", "setp", "shf", "shl", "shr",
  "sin", "slct", "sqrt", "sub", "subc", "szext", "tanh", "testp", "xor"]

/-- Of those, the ones that also read the carry flag, which is no operand. -/
def carried : List String := ["addc", "subc", "madc"]

/-- Prefixes of operations this semantics gives no effect: they only add order (so leaving them out adds
races), end a resource's lifetime, change a register budget, touch global memory or store an argument of a call. -/
def inert : List String := ["setmaxnreg.dec.", "setmaxnreg.inc.", "fence.mbarrier_init.", "fence.proxy.",
  "fence.acq_rel.", "fence.sc.",
  "membar.", "st.global.", "st.param.", "tcgen05.relinquish_alloc_permit.", "tcgen05.dealloc.", "griddepcontrol."]

def bits (op : String) : Option Nat :=
  match op.splitOn "." |>.getLast? with
  | some "b16" | some "u16" | some "s16" => some 16
  | some "b32" | some "u32" | some "s32" => some 32
  | some "b64" | some "u64" | some "s64" => some 64
  | some "b8" | some "u8" | some "s8" => some 8
  | some "f32" => some 32
  | some "f64" => some 64
  | some "b128" => some 128
  | _ => none

def width (op : String) : Option Nat := do
  let parts := op.splitOn "."
  return (if parts.contains "v2" then 2 else if parts.contains "v4" then 4 else 1) * ((← bits op) / 8)

def comparison : String → Option Cmp
  | "eq" => some .eq | "ne" => some .ne | "lt" => some .lt | "le" => some .le | "gt" => some .gt | "ge" => some .ge
  | _ => none

/-- Special registers with one value in the whole CTA. -/
def ctaWide : List String := [ownRank, "%ctaid.x", "%ctaid.y", "%ctaid.z",
  "%nctaid.x", "%nctaid.y", "%nctaid.z", "%ntid.x", "%ntid.y", "%ntid.z"]

/-- Register operations modeled exactly. -/
def exact (n : Names) (op : String) (args : List Operand) : Option (List Instr) := do
  let un (f : Alu) (w : Nat) (d a : Operand) := do return [Instr.alu (← n.reg d) f [← n.src w a]]
  let bin (f : Alu) (w : Nat) (d a b : Operand) (v := w) := do
    return [Instr.alu (← n.reg d) f [← n.src w a, ← n.src v b]]
  -- A signed `cvt` extends the sign of its result to the declared width of `d`, which may exceed the result's (PTX ISA 9.5
  -- §9.7.10.24, §9.4.1). Without that width the value is unknown. An unsigned one leaves zeros there, as `mov` does.
  let signed (src res : Nat) (d a : Operand) := do
    let w ← n.bits d
    guard (res ≤ w)
    un (.sext (min src res) w) src d a
  let ty := (op.splitOn ".").getLast?.getD ""
  let integer := ["b16", "u16", "s16", "b32", "u32", "s32", "b64", "u64", "s64"].contains ty
  match op.splitOn ".", args with
  | ["mov", "pred"], [d, a] => if n.isPred a then return [.alu (← n.reg d) .por [.reg (← n.reg a), .imm 0]] else un (.mov 1) 1 d a
  | ["mov", _], [d, a] =>
    if a == .atom "%tid.x" then return [.alu (← n.reg d) (.mov 32) [.tid]]
    if a == .atom "%laneid" then return [.alu (← n.reg d) (.mov 32) [.laneid]]
    guard integer
    let w ← bits op
    match d, a with
    | _, .vector [x, y] => guard (w == 64); return [.alu (← n.reg d) .pack [← n.src 32 (.atom x), ← n.src 32 (.atom y)]]
    | .vector [x, y], _ =>
      guard (w == 64)
      let half (f : Alu) (r : String) := do if r == "_" then return [] else un f 64 (.atom r) a
      return (← half .lo x) ++ (← half .hi y)
    | _, .atom x => if ctaWide.contains x then return [.alu (← n.reg d) (.mov w) [.launch x]] else un (.mov w) w d a
    | _, _ => none
  | [f, _], [d, a, b] =>
    guard (integer || ty == "pred")
    if ty == "pred" then
      match f with
      | "and" => bin .pand 1 d a b | "or" => bin .por 1 d a b | "xor" => bin .pxor 1 d a b | _ => none
    else
      let w ← bits op
      match f with
      | "add" => bin (.add w) w d a b | "sub" => bin (.sub w) w d a b
      | "and" => bin .and w d a b | "or" => bin .or w d a b | "xor" => bin .xor w d a b
      | "shl" => bin (.shl w) w d a b (v := 32)
      | "shr" => bin (if ty.startsWith "s" then .sar w else .shr w) w d a b (v := 32)
      | _ => none
  | ["mad", "lo", _], [d, a, b, c] =>
    guard integer; let w ← bits op; return [.alu (← n.reg d) (.mad w) [← n.src w a, ← n.src w b, ← n.src w c]]
  | ["mul", "lo", _], [d, a, b] =>
    guard integer; let w ← bits op; return [.alu (← n.reg d) (.mad w) [← n.src w a, ← n.src w b, .imm 0]]
  | ["neg", _], [d, a] => guard integer; let w ← bits op; return [.alu (← n.reg d) (.sub w) [.imm 0, ← n.src w a]]
  | ["not", "pred"], [d, a] => un .pnot 1 d a
  | ["selp", _], [d, a, b, p] =>
    guard integer
    let w ← bits op
    return [.alu (← n.reg d) .sel [← n.src w a, ← n.src w b, .reg (← n.reg p)]]
  | ["setp", c, _], [d, a, b] =>
    guard integer
    let w ← bits op
    bin (.cmp (← comparison c) (ty.startsWith "s") w) w d a b
  | ["cvt", "u64", "u32"], [d, a] => un (.mov 32) 32 d a
  | ["cvt", "u16", "u32"], [d, a] => un (.mov 16) 32 d a
  | ["cvt", "u32", "u16"], [d, a] => un (.mov 16) 16 d a
  | ["cvt", "s8", "s32"], [d, a] => signed 32 8 d a
  | ["cvt", "s16", "s8"], [d, a] => signed 8 16 d a
  | ["cvt", "s32", "s8"], [d, a] => signed 8 32 d a
  | ["cvt", "s32", "s16"], [d, a] => signed 16 32 d a
  | ["mul", "wide", "s16"], [d, a, b] => bin (.mulWide 16) 16 d a b
  | ["shfl", "sync", "idx", "b32"], [d, a, .atom "0", .atom clamp, .atom "-1"] =>
    guard (clamp == "31" || clamp == "0"); return [.cast (← n.reg d) (← n.reg a)]
  | "vote" :: "sync" :: _, [d, _, .atom "-1"] =>
    guard (["vote.sync.all.pred", "vote.sync.any.pred", "vote.sync.uni.pred", "vote.sync.ballot.b32"].contains op)
    return [.cast (← n.reg d) none]
  -- An address of this CTA means the same in its cluster. One of another CTA is some function of the operands. The two
  -- scratch registers are none that a name can stand for.
  | ["mapa", "shared::cluster", "u32"], [d, a, r] =>
    let a ← n.src 32 a
    let r ← n.src 32 r
    return [.app 14 op a r (.imm 0), .alu 30 (.cmp .eq false 32) [r, .launch ownRank],
      .alu (← n.reg d) .sel [a, .reg 14, .reg 30]]
  | _, _ => none

/-- `ld.param` from a constant address: each register gets a value of the launch. The address must be a parameter that no
register in scope can hide from `ptxas`. It is not enough that the decoder knows no such register. A signed type
narrower than the register extends the sign, which `mov` does not. -/
def parameter (n : Names) (op : String) (args : List Operand) : Option (List Instr) := do
  guard (op.startsWith "ld.param.")
  let [d, .address x disp] := args | none
  let w ← bits op
  guard (n.params.contains x && (n.find x).isNone && !n.ranged x && disp.all fun d => (literal 32 d).isSome)
  guard (!["s8", "s16", "s32"].contains ((op.splitOn ".").getLast?.getD ""))
  let ds := match d with | .vector rs => rs.map Operand.atom | d => [d]
  let a := disp.elim x (s!"{x}+{·}")
  (ds.mapIdx fun i r => (i, r)).filter (·.2 != .atom "_") |>.mapM fun (i, r) =>
    return .alu (← n.reg r) (.mov w) [.launch s!"{op} [{a}] {i}"]

def bulk (way : String) (op : String) : Bool :=
  (List.range 5).any fun d => op.startsWith s!"cp.async.bulk.tensor.{d + 1}d.{way}"
/-- A multicast copy also fills other CTAs of the cluster, and one CTA is all there is here. -/
def bulkCopy (op : String) : Bool :=
  bulk "shared::cta.global.tile.mbarrier::complete_tx::bytes" op && !(op.splitOn ".").any (·.startsWith "multicast::")
def bulkStore : String → Bool := bulk "global.shared::cta.tile.bulk_group"

/-- `cp.async.{ca,cg}.shared.global [dst], [src], size{, src-size | ignore-src}` (PTX ISA 9.5 §9.7.10.28.3.1). With a
prefetch size, which is a hint. All of `size` is written, with zeros for what the source does not give, as for a source that
a predicate `ignore-src` turns off. -/
def globalCopy (n : Names) (level : String) (args : List Operand) : Option Instr := do
  let dst :: .address .. :: size :: rest := args | none
  let dst ← n.addr dst
  let size ← n.src 32 size
  let .imm size := size | none
  guard ((if level == "ca" then [4, 8, 16] else [16]).contains size)
  match rest with
  | [] => return .cp dst size none
  | [x] =>
    let x ← n.src 32 x
    match x with
    | .imm m => guard (m ≤ size)
    -- A register of a nested block may be of any type. If it is a predicate, this asks for more than PTX does.
    | .reg r => if r % 16 == 5 then return .cp dst size none
    | _ => none
    return .cp dst size (some x)
  | _ => none

/-- `shfl.sync` between the lanes of a warp, other than `Instr.cast`. What a lane receives is left arbitrary, so it matters
only that the whole warp takes part. -/
def shuffles (n : Names) : List String → List Operand → Bool
  | ["shfl", "sync", "idx", "b32"], [_, _, from_, .atom "31", .atom "-1"] => from_ == .atom "31" || (n.reg from_).isSome
  | ["shfl", "sync", "idx", "b32"], [_, _, _, .atom "6175", .atom "-1"] => true  -- lane k of each group of 8
  | ["shfl", "sync", "up", "b32"], [_, _, _, .atom "0", .atom "-1"] => true
  | ["shfl", "sync", "down", "b32"], [_, _, _, .atom "31", .atom "-1"]
  | ["shfl", "sync", "bfly", "b32"], [_, _, _, .atom "31", .atom "-1"] => true
  | _, _ => false

/-- The value of an integer literal of 32 bits. `-1` and `0xffffffff` are one mask, `0` and `0x0` one barrier. -/
def constant : Operand → Option Nat
  | .atom s => literal 32 s
  | _ => none

/-- The spellings of `barrier.sync`: `bar.sync` is `barrier.sync.aligned`, and `.cta` changes nothing (PTX ISA 9.5
§9.7.15.1). -/
def ctaBarriers : List String := ["bar.sync", "bar.cta.sync", "barrier.sync", "barrier.sync.aligned", "barrier.cta.sync",
  "barrier.cta.sync.aligned"]

/-- Barrier 0 is modeled where the whole CTA takes part. On another of the 16 barriers nobody waits here, which only adds
interleavings. A thread count must be a multiple of the warp size. An operand of another form may name barrier 0. -/
def ctaBarrier (op : String) (args : List Operand) : Instr :=
  match args.map constant with
  | [some 0] => .sync
  | [some i] => if i < 16 then .nop else .bad s!"{op} on barrier {i}, and there are 16"
  | [some 0, _] => .bad s!"{op} on barrier 0 with a thread count"
  | [some i, some n] => if i < 16 && 0 < n && n % 32 == 0 then .nop else .bad s!"{op} on barrier {i} for {n} threads"
  | _ => .bad s!"{op} with an operand that is no literal"

/-- Memory and synchronization. -/
def effectful (n : Names) (op : String) (args : List Operand) : Option (List Instr) := do
  let dests := args.head?.bind n.dests
  if ctaBarriers.contains op then
    if let [id, count] := args then
      if let some r := n.reg id then
        if let some m := constant count then
          if 0 < m && m % 32 == 0 then return [.named (.reg r)]
    return [ctaBarrier op args]
  match op, args with
  | "elect.sync", [.alt d p, all] => guard (all == .atom "-1"); return [.elect (← n.dests (.atom d)) (← n.reg (.atom p))]
  | "mbarrier.init.shared.b64", [a, c] | "mbarrier.init.shared::cta.b64", [a, c] => return [.init (← n.addr a) (← n.src 32 c)]
  | "mbarrier.try_wait.parity.shared.b64", p :: a :: x :: _
  | "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64", p :: a :: x :: _
  | "mbarrier.test_wait.parity.shared.b64", p :: a :: x :: _ =>
    return [.wait (← n.reg p) (← n.addr a) (← n.src 32 x)]
  | "mbarrier.arrive.shared.b64", [d, a, c] => return [.arrive (← n.dests d) (← n.addr a) (← n.src 32 c)]
  | "mbarrier.arrive.expect_tx.shared.b64", [d, a, c] => return [.expect (← n.dests d) (← n.addr a) (← n.src 32 c)]
  -- A lane outside of the mask makes it undefined, and which lanes come here is known for a whole warp only.
  | "bar.warp.sync", [mask] =>
    return if constant mask == some (2 ^ 32 - 1) then [.rally, .disperse] else [.bad "bar.warp.sync with a mask other than -1"]
  -- Without `.noinc` it also raises the count of the barrier.
  | "cp.async.mbarrier.arrive.noinc.shared.b64", [a] | "cp.async.mbarrier.arrive.noinc.shared::cta.b64", [a] =>
    return [.cpArrive (← n.addr a)]
  | "cp.async.bulk.commit_group", [] => return [.group]
  | "cp.async.bulk.wait_group", [.atom n] | "cp.async.bulk.wait_group.read", [.atom n] => return [.drain (← literal 32 n)]
  | "fence.proxy.async", [] | "fence.proxy.async.shared::cta", [] => return [.fence .smemAsync]
  | "tcgen05.fence::after_thread_sync", [] => return [.tfence true]
  | "tcgen05.fence::before_thread_sync", [] => return [.tfence false]
  | "tcgen05.wait::ld.sync.aligned", [] => return [.fence .tmemLoad]
  | "tcgen05.wait::st.sync.aligned", [] => return [.fence .tmemStore]
  | "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64", [a]
  | "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cta.b64", [a] => return [.commit (← n.addr a)]
  | _, _ =>
    if let "cp" :: "async" :: level :: space :: "global" :: hint := op.splitOn "." then
      if ["ca", "cg"].contains level && ["shared", "shared::cta"].contains space &&
          [[], ["L2::64B"], ["L2::128B"], ["L2::256B"]].contains hint then
        return [← globalCopy n level args]
    if bulkCopy op then
      let (d :: _ :: w :: _) := args | none
      return [.copy (← n.addr d) (← n.addr w) none]
    if bulkStore op then
      let [_, a, _] := args | none
      return [.bulkStore (← n.addr a) none]
    if op == "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" then
      let [d, _, c, w] := args | none
      return [.copy (← n.addr d) (← n.addr w) (some (← n.src 32 c))]
    if op.startsWith "cp.reduce.async.bulk.global.shared::cta.bulk_group." then
      let [_, a, c] := args | none
      return [.bulkStore (← n.addr a) (some (← n.src 32 c))]
    if op.startsWith "tcgen05.mma.cta_group::1." then
      let (_ :: a :: b :: desc :: _) := args | none
      let b := Src.reg (← n.reg b)
      -- `[a]` is an operand in TMEM.
      let a ← match a with | .address .. => (n.addr a).map fun _ => b | _ => (n.reg a).map .reg
      -- A literal must be read: `ptxas` knows forms that `literal` does not, such as `0X8000`.
      return [.mma a b (← n.src 32 desc)]
    if op.startsWith "tcgen05.ld.sync.aligned." then return [.tmemLoad (← dests)]
    if op.startsWith "tcgen05.st.sync.aligned." then return [.tmemStore]
    if op.startsWith "tcgen05.alloc.cta_group::1." then return [.store (← args.head?.bind n.addr) 4]
    if op.startsWith "ld.shared." then
      let [d, a] := args | none
      return [.load (← n.dests d) (← n.addr a) (← width op)]
    if op.startsWith "st.shared." then
      let [a, _] := args | none
      return [.store (← n.addr a) (← width op)]
    -- Each lane names one 16-byte row of an 8x8 matrix, and gets elements of other lanes' rows.
    if op.startsWith "ldmatrix.sync.aligned.m8n8." && op.endsWith ".shared.b16" then
      let [d, a] := args | none
      return [.load [] (← n.addr a) 16, .havoc (← n.dests d)]
    if op.startsWith "stmatrix.sync.aligned.m8n8." && op.endsWith ".shared.b16" then
      let [a, _] := args | none
      return [.store (← n.addr a) 16]
    if op.startsWith "mma.sync.aligned." || op.startsWith "movmatrix.sync.aligned." then return [.havoc (← dests)]
    if shuffles n (op.splitOn ".") args then return [.meet, .havoc [← args.head?.bind n.reg]]
    if op.startsWith "ld.global." then
      let [d, a] := args | none
      return [.fetch (← n.dests d) (← n.addr a)]
    if op.startsWith "ld.param." || op.startsWith "ld.const." || op.startsWith "atom.global." then return [.havoc (← dests)]
    if op.startsWith "tensormap.replace." && (op.splitOn ".").contains "global" then return [.nop]
    if inert.any op.startsWith then return [.nop]
    none

/-- A register operation as a function of its operands. Its text names the function. -/
def function (n : Names) (op : String) (args : List Operand) : Option Instr := do
  guard (!carried.contains ((op.splitOn ".").head?.getD ""))
  let d :: xs := args | none
  let f := s!"{op}/{xs.length}"
  match ← xs.mapM (n.src 64) with
  | [x] => return .app (← n.reg d) f x (.imm 0) (.imm 0)
  | [x, y] => return .app (← n.reg d) f x y (.imm 0)
  | [x, y, z] => return .app (← n.reg d) f x y z
  | _ => none

def decodeOp (n : Names) (op : String) (args : List Operand) : List Instr :=
  if let some is := exact n op args then is
  else if let some is := parameter n op args then is
  else if let some is := effectful n op args then is
  else if registerOps.contains ((op.splitOn ".").head?.getD "") then
    match function n op args, args.head?.bind n.dests with
    | some i, _ => [i]
    | none, some ds => [.havoc ds]
    | none, none => [.bad s!"unreadable operands of {op}"]
  else [.bad s!"unmodeled instruction {op}"]

/-- A lane that runs this needs the rest of its warp: PTX defines `bar.sync` as `barrier.sync.aligned`. -/
def together (op : String) : Bool := (op.splitOn ".").contains "aligned" || op.startsWith "bar.sync" ||
  op.startsWith "bar.cta.sync"

/-! ## The module -/

/-- An instruction whose branch target is still a label, or a branch over the next `n` items. -/
inductive Item where
  | op (i : Instr)
  | jump (guard : Option (Nat × Bool)) (uni : Bool) (label : String)
  | over (guard : Nat × Bool) (n : Nat)

structure Body where
  items : Array (Item × Nat × String) := #[]
  labels : Std.HashMap String Nat := {}
  /-- Enclosing `{ }` blocks, innermost first. -/
  blocks : List (Nat × List (String × Nat)) := []
  opened : Nat := 0
  params : List String
  widths : List (String × Nat) := []

def Body.names (b : Body) : Names := ⟨b.blocks.flatMap (·.2), b.params, b.widths⟩

def Body.label (b : Body) (l : String) : String :=
  if l.startsWith "$" then l else s!"{(b.blocks.head?.map (·.1)).getD 0}/{l}"

def Body.instruction (b : Body) (guard : Option (Nat × Bool)) (op : String) (args : List Operand) : List Item :=
  match op, args with
  | "bra", [.atom l] => [.jump guard false (b.label l)]
  | "bra.uni", [.atom l] => [.jump guard true (b.label l)]
  | "ret", [] | "exit", [] => [.op (if guard.isSome then .bad "guarded return" else .ret)]
  | _, _ =>
    let is := decodeOp b.names op args
    if together op then
      if guard.isNone then .op .meet :: is.map .op else [.op (.bad s!"guarded {op}, which a warp must run together")]
    else match guard with
    | none => is.map .op
    | some (p, b) =>
      -- An MMA under a guard is one behind a branch.
      if is.all (· matches .mma ..) then .over (p, !b) is.length :: is.map .op
      -- A guarded register write may or may not happen; anything else guarded, a broadcast too, is not modeled.
      else is.map fun
        | .alu d .. | .app d .. => .op (.havoc [d])
        | .havoc ds | .fetch ds _ => .op (.havoc ds)
        | .nop => .op .nop
        | _ => .op (.bad s!"guarded {op}")

/-- Whether a nested block may declare the register `s`. The decoder reads the SMEM window and the special registers by
name in every scope, so no declaration may take such a name. Of the names with a `%`, only those in `files` and
Warpdrive's numbered drain tags are known to be no special register. The latter are ordinary nested locals,
not waivers for this checker. Next to a range `a<4>`, `ptxas` takes `a02` for `a2`, though `a02` is declared around it. -/
def declarable (s : String) : Bool :=
  let drain := s.dropRight (digits s).length == "%warpdrive_tmem_drain_" && !(digits s).isEmpty
  identifier s && s != shmem && !twisted s && (!s.startsWith "%" || (({} : Names).find s).isSome || drain)

/-- The names a nested block declares by `a`, or by `a<4>`: `a0` to `a3`. Of a range `a1<2>`, `ptxas` never finds `a10`: it
looks for a range `a` with a register 10, also in the blocks around. -/
def Declared.spread (d : Declared) : Option (List String) :=
  match d.count with
  | none => some [d.name]
  | some n => do
    let n ← literal 32 n
    guard (0 < n && n ≤ 64 && !d.name.startsWith "%" && !d.name.back.isDigit)
    return (List.range n).map fun i => s!"{d.name}{i}"

/-- The entry may declare ranges only, such as `%r<8>`: `Names.reg` numbers their registers by name. A nested
block may declare single registers, and ranges `a<4>` of names without a `%`: other ones would shadow the entry's. -/
def Body.declare (b : Body) (k : Nat) (ds : List Declared) : Except String Body := do
  match b.blocks with
  | [] =>
    if let some d := ds.find? fun d => d.count.isNone || !files.any (·.1 == d.name) then
      .error <| s!"line {k}: the entry may declare only register ranges like %r<8>, " ++
        s!"not {d.count.elim d.name fun n => s!"{d.name}<{n}>"}"
    return b
  | (id, regs) :: rest =>
    let some names := (ds.mapM Declared.spread).map List.flatten
      | .error s!"line {k}: a parameterized register declaration in a nested block is not modeled"
    if let some r := names.find? (!declarable ·) then .error s!"line {k}: a nested block may not declare {r}"
    let fresh := names.mapIdx fun i r => (r, 16 * (1000000 * id + regs.length + i) + 15)
    return { b with blocks := (id, fresh ++ regs) :: rest }

/-- Whether a nested block may declare the variable `s` for a call. It may hide no register and no parameter of the entry:
the decoder looks both up by name, and does not know that `s` stands in between. -/
def Body.vacant (b : Body) (s : String) : Bool :=
  !b.blocks.isEmpty && declarable s && (b.names.find s).isNone && !b.names.ranged s && !b.params.contains s

def Body.step (b : Body) (l : Line) : Except String Body := do
  match l.stmt with
  | .open => return { b with blocks := (b.opened + 1, []) :: b.blocks, opened := b.opened + 1 }
  | .close => return { b with blocks := b.blocks.tail }
  | .reg ty ds =>
    let b ← b.declare l.line ds
    let some w := bits ty | return b
    return if b.blocks.isEmpty then { b with widths := ds.map (·.name, w) ++ b.widths } else b
  | .param p =>
    if !b.vacant p.name then .error s!"line {l.line}: no variable for a call may be declared here as {p.name}"
    return b
  | .pragma _ | .loc .. => return b
  | .label s =>
    if b.labels.contains (b.label s) then .error s!"line {l.line}: duplicate label {b.label s}"
    return { b with labels := b.labels.insert (b.label s) b.items.size }
  | .instr guard op args =>
    let guard ← guard.mapM fun (neg, p) => match b.names.find p with
      | some r => .ok (r, !neg)
      | none => .error s!"line {l.line}: unknown guard {p}"
    return { b with items := (b.instruction guard op args).foldl (fun a i => a.push (i, l.line, l.text)) b.items }

def Body.link (b : Body) : Except String (Array Instr) :=
  b.items.zipIdx.mapM fun ((i, line, _), at_) => match i with
    | .op i => .ok i
    | .over g n => .ok (.br (some g) false (at_ + 1 + n))
    | .jump g u l => match b.labels[l]? with
      | some n => .ok (.br g u n)
      | none => .error s!"line {line}: no label {l}"

/-! ## Branches that decide about aligned instructions

A broadcast is an aligned instruction here too. Such a branch can lead a lane past the instruction to `ret` on one
side but not on the other: the instruction is control dependent on it. What such a branch depends on decides as well:
another branch, also one that only picks which of several instructions computes something the guard is made of. Any
other branch rejoins first, like the poll loop of a wait or an `elect.sync` block. -/

def srcs (xs : List Src) : List Nat := xs.filterMap fun | .reg r => some r | _ => none

def defs : Instr → List Nat
  | .alu d .. | .cast d _ | .app d .. => [d]
  | .havoc ds | .fetch ds _ => ds
  | .elect ds p => p :: ds
  | .wait p .. => [p]
  | i => i.defs

/-- What a register operation reads. -/
def uses : Instr → List Nat
  | .named x => srcs [x]
  | .cp dst _ size => srcs (dst.reg :: size.toList)
  | .cpArrive w => srcs [w.reg]
  | .alu _ _ xs => srcs xs
  | .app _ _ x y z => srcs [x, y, z]
  | .fetch _ a | .load _ a _ => srcs [a.reg]
  | _ => []

/-- The instructions from which some path returns without running `x`. -/
def returns (code : Array Instr) (before : Array (List Nat)) (x : Nat) : Array Bool := Id.run do
  let mut out := Array.replicate code.size false
  let mut work := #[]
  for i in [0:code.size] do
    if i != x && code[i]! == .ret then
      out := out.set! i true
      work := work.push i
  while !work.isEmpty do
    let i := work.back!
    work := work.pop
    for j in before[i]! do
      if j != x && !out[j]! then
        out := out.set! j true
        work := work.push j
  return out

/-- Turn the deciding branches into `Instr.steer`. Every instruction must be able to return, or a path that never does
could avoid an aligned instruction unnoticed; the error is one that cannot. -/
def steer (code : Array Instr) : Except Nat (Array Instr) := do
  let mut before := Array.replicate code.size []
  for i in [0:code.size] do
    for j in code[i]!.successors i do before := before.modify j (i :: ·)
  if let some i := (returns code before code.size).findIdx? (!·) then throw i
  let forks := (Array.range code.size).filter fun i => code[i]! matches .br (some _) ..
  let mut sets : Std.HashMap Nat (List Nat) := {}
  for i in [0:code.size] do
    for d in defs code[i]! do sets := sets.insert d (i :: sets.getD d [])
  let mut code := code
  let mut work := (Array.range code.size).filter fun i => code[i]! matches .meet | .rally | .cast ..
  let mut seen : Std.HashSet Nat := {}
  while !work.isEmpty do
    let out := returns code before work.back!
    work := work.pop
    for i in forks do
      if let .br (some (p, b)) _ n := code[i]! then
        if out.getD n false != out.getD (i + 1) false then
          code := code.set! i (.steer p b n)
          work := work.push i
          let mut regs := [p]
          while !regs.isEmpty do
            let r := regs.head!
            regs := regs.tail
            if !seen.contains r then
              seen := seen.insert r
              let at_ := sets.getD r []
              if at_.length > 1 then work := work ++ at_
              regs := at_.flatMap (uses code[·]!) ++ regs
  return code

/-- The lanes of a one-dimensional `.reqntid`. -/
def threads : Directive → Option Nat
  | .setting ".reqntid" [x, "1", "1"] => do let n ← literal 32 x; guard (0 < n); return n
  | _ => none

def Entry.threads (e : Entry) : Except String Nat :=
  (e.after.findSome? Ptx.threads).elim (.error "no one-dimensional .reqntid") .ok

def read (text : String) (one : Bool := false) : Except String Module :=
  (parse text one).mapError fun (k, why) =>
    if k == 0 then why else s!"line {k}: {why} {((text.splitOn "\n").getD (k - 1) "").trim}"

/-- The name of each entry of a module, and how many lanes it has. -/
def entries (text : String) : Except String (List (String × Nat)) := do
  (← read text).entries.toList.mapM fun e => return (e.name, ← e.threads)

/-- The program of the entry with this name. Without one, the module must have a single entry. -/
def decode (text : String) (entry : Option String := none) : Except String Program := do
  let m ← read text entry.isNone
  let [e] := m.entries.toList.filter fun e => entry.all (· == e.name)
    | .error s!"expected one .entry {entry.getD ""}"
  let n ← e.threads
  if !m.before.any (· matches .shared "1024" ".b8" "__dynamic_shmem__0") then .error "no 1 KiB-aligned dynamic SMEM window"
  let b ← e.body.foldlM Body.step { params := e.params.map (·.name) }
  let source := b.items.map (·.2)
  let code ← (steer (← b.link)).mapError fun i => s!"line {(source.getD i (0, "")).1}: no path from here returns"
  return { threads := n, code, source }

/-! ## The check notices what a rule of the grammar would drop -/

private def sample : String := ".version 9.4\n.target sm_100a\n.extern .shared .align 1024 .b8 __dynamic_shmem__0[];
.extern .func (.param .b32 r) f (.param .b64 x, .param .b32 y) .noreturn;\n.func g();\n.global .align 1 .b8 s[2] = {97, 0};
.visible .entry k(\n.param .align 8 .b8 a[16], .param .u32 b\n)\n.reqntid 64, 1, 1
{\n.reg .b32 %r<8>;\n.loc 1 2 3\nL: // blanks\n@!%p1 bra L;
{ .reg .b64 x, y<2>; mov.b64 {_, %r1}, x; elect.sync %r1|%p1, -1; add.s32\x0c%r1, %r2, 8; }
cp.async.bulk [%r1+-16], [%rd1, {%r1, %r2}], [%r3];\n.pragma \"nounroll\";
{ .param .align 8 .b8 q[8]; call.uni (r), f, (q, q); }\nret;\n}\n.entry j()\n.reqntid 32, 1, 1\n{\nret;\n}\n"

/-- Whether the tree of `sample`, after `edit`, still passes for its text. -/
private def passes (edit : Module → Module) : Bool :=
  (do (edit (← parse sample)).check (← lex sample) : Except Fault Unit).isOk

private def first (edit : Entry → Entry) (m : Module) : Module := { m with entries := m.entries.modify 0 edit }

/-- The statement `i` without its guard and its last operand or name. -/
private def cut (i : Nat) : Module → Module := first fun e =>
  { e with body := e.body.modify i fun l => { l with stmt := match l.stmt with
    | .instr _ op args => .instr none op args.dropLast
    | .reg type names => .reg type names.dropLast
    | .param p => .param { p with size := none }
    | .loc file line _ => .loc file line ""
    | s => s } }

/-- The directive `i` without one of its parts. -/
private def trim (i : Nat) (m : Module) : List Module :=
  let change (d : Directive) : Module := { m with before := m.before.set! i d }
  match m.before[i]? with
  | some (.func extern result name params noreturn) =>
    [change (.func (!extern) result name params noreturn), change (.func extern result name params (!noreturn))] ++
      (if result.isSome then [change (.func extern none name params noreturn)] else []) ++
      (if params.isEmpty then [] else [change (.func extern result name params.tail noreturn)])
  | some (.global align type name size values) => [change (.global align type name size values.dropLast)]
  | _ => []

#guard passes id
#guard (List.range 18).all fun i => !passes (first fun e => { e with body := e.body.eraseIdx! i })
#guard [0, 1, 3, 5, 6, 7, 8, 10, 13, 14].all fun i => !passes (cut i)
#guard (List.range 6).all fun i => !passes fun m => { m with before := m.before.eraseIdx! i }
#guard ((parse sample).toOption.map fun m => (List.range 6).map fun i => (trim i m).length) == some [0, 0, 0, 4, 2, 1]
#guard ((parse sample).toOption.map fun m => (List.range 6).flatMap (trim · m)).any (·.all fun m => !passes fun _ => m)
#guard !passes (first fun e => { e with after := #[] })
#guard !passes (first fun e => { e with params := e.params.tail })
#guard !passes fun m => { m with entries := m.entries.pop }
#guard (entries sample).toOption == some [("k", 64), ("j", 32)]

end Warpdrive.Tier2.Ptx
