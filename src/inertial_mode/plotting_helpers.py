def math_ticklabel0(val, pos):
    return f"${int(val)}$"

def math_ticklabel1(val, pos):
    return f"${val:.1f}$"

def math_ticklabel2(val, pos):
    return f"${val:.2f}$"

def mathdegree_ticklabel(val, pos):
    return f"${val}\\degree$"
