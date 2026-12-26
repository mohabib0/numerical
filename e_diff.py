"""العضو E: الفروق المحدودة."""
from common import positive


def forward_diff(f, x, h):
    positive(h, "h")
    return (f(x + h) - f(x)) / h


def backward_diff(f, x, h):
    positive(h, "h")
    return (f(x) - f(x - h)) / h


def central_diff(f, x, h):
    positive(h, "h")
    return (f(x + h) - f(x - h)) / (2 * h)


def second_diff(f, x, h):
    positive(h, "h")
    return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2


def h_table(f, x, hs, exact1, exact2):
    """خطأ كل طريقة عند كل h."""
    return [{"h": h,
             "forward": forward_diff(f, x, h), "backward": backward_diff(f, x, h),
             "central": central_diff(f, x, h), "second": second_diff(f, x, h),
             "err_forward": abs(forward_diff(f, x, h) - exact1),
             "err_central": abs(central_diff(f, x, h) - exact1),
             "err_second": abs(second_diff(f, x, h) - exact2)} for h in hs]
