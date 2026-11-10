from lark import Lark, Transformer

grammar = """
    // zero o più assegnazioni prima di un if
    ?start: program
    program: top_assignment* if_statement 

    // assegnazioni prima dell'if
    top_assignment: CNAME "=" SIGNED_INT ";"
    
    // assegnazioni dentro il blocco if
    block_assignment: CNAME "=" SIGNED_INT ";"

    // struttura dell'if, il blocco else è opzionale
    if_statement: "if" "(" or_expr ")" block ("else" block)?
    block: "{" block_assignment* "}"
    
    // or
    ?or_expr: and_expr
            | or_expr "||" and_expr -> log_or

    // and
    ?and_expr: eq_expr
             | and_expr "&&" eq_expr -> log_and

    // uguaglianza (==, !=)
    ?eq_expr: rel_expr
            | eq_expr "==" rel_expr -> eq
            | eq_expr "!=" rel_expr -> neq

    // operatori relazionali (<, <=, >, >=)
    ?rel_expr: unary_expr
             | rel_expr "<" unary_expr -> lt
             | rel_expr "<=" unary_expr -> le
             | rel_expr ">" unary_expr -> gt
             | rel_expr ">=" unary_expr -> ge

    // operatori unari (NOT logico, negazione matematica)
    ?unary_expr: "!" unary_expr -> log_not
               | "-" unary_expr -> neg
               | atom

    // atomi (numeri, variabili, parentesi)
    ?atom: SIGNED_INT -> number
         | CNAME      -> var
         | "(" or_expr ")"

    %import common.CNAME
    %import common.SIGNED_INT
    %import common.WS
    %ignore WS
"""

class CTransformer(Transformer):
    def __init__(self):
        super().__init__()
        self.env = {}

    def c_bool(self, val):
        return bool(val)

    def top_assignment(self, args):
        name = str(args[0])
        val = int(args[1])
        self.env[name] = val
        return ('assign', name, val)

    def block_assignment(self, args):
        name = str(args[0])
        val = int(args[1])
        return ('assign', name, val)

    def block(self, args):
        return args
    
    def if_statement(self, args):
        condition_val = args[0]
        if_block = args[1]
        else_block = args[2] if len(args) > 2 else None

        is_true = self.c_bool(condition_val)

        print(f"Truth Value della condizione: {'TRUE (1)' if is_true else 'FALSE (0)'}")

        if is_true:
            print("Ramo eseguito: IF branch")
            for _, name, val in if_block:
                self.env[name] = val
        else:
            if else_block is not None:
                print("Ramo eseguito: ELSE branch")
                for _, name, val in else_block:
                    self.env[name] = val
            else:
                print("Ramo eseguito: Nessuno (Condizione falsa e nessun else presente)")

        return self.env

    def program(self, args):
        return self.env
    
    def number(self, args):
        return int(args[0])

    def var(self, args):
        name = str(args[0])
        return self.env.get(name, 0)

    def log_or(self, args):
        return bool(args[0] or args[1])

    def log_and(self, args):
        return bool(args[0] and args[1])

    def log_not(self, args):
        return not args[0]

    def eq(self, args):  return args[0] == args[1]
    def neq(self, args): return args[0] != args[1]
    def lt(self, args):  return args[0] < args[1]
    def le(self, args):  return args[0] <= args[1]
    def gt(self, args):  return args[0] > args[1]
    def ge(self, args):  return args[0] >= args[1]

    # Operatore unario matematico (es. -5)
    def neg(self, args):
        return -args[0]


if __name__ == "__main__":
    parser = Lark(grammar, parser='lalr')

    c_code = """
    a = 10;
    b = 20;
    status = 1;

    if (((a > b)||(b>=3)) && !status) {
        z=1;
    } else {
        z=3;
    }
    """

    tree = parser.parse(c_code)
    print(tree.pretty())

    transformer = CTransformer()
    final_env = transformer.transform(tree)
    
    print(final_env)