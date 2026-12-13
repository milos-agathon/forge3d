use super::*;

pub(super) fn eval_sub(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    if arr.len() == 2 {
        let a = dispatch::evaluate_expression(arr.get(1)?, ctx)?.as_f64()?;
        return Some(Value::Number(serde_json::Number::from_f64(-a)?));
    }
    binary_number(arr, ctx, |a, b| Some(a - b))
}

pub(super) fn eval_div(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    binary_number(arr, ctx, |a, b| if b == 0.0 { None } else { Some(a / b) })
}

pub(super) fn eval_mod(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    binary_number(arr, ctx, |a, b| if b == 0.0 { None } else { Some(a % b) })
}

pub(super) fn eval_pow(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    binary_number(arr, ctx, |a, b| Some(a.powf(b)))
}

pub(super) fn unary_number(
    arr: &[Value],
    ctx: &EvalContext,
    op: impl FnOnce(f64) -> f64,
) -> Option<Value> {
    let a = dispatch::evaluate_expression(arr.get(1)?, ctx)?.as_f64()?;
    Some(Value::Number(serde_json::Number::from_f64(op(a))?))
}

fn binary_number(
    arr: &[Value],
    ctx: &EvalContext,
    op: impl FnOnce(f64, f64) -> Option<f64>,
) -> Option<Value> {
    let a = dispatch::evaluate_expression(arr.get(1)?, ctx)?.as_f64()?;
    let b = dispatch::evaluate_expression(arr.get(2)?, ctx)?.as_f64()?;
    Some(Value::Number(serde_json::Number::from_f64(op(a, b)?)?))
}

pub(super) fn reduce_numbers(
    arr: &[Value],
    ctx: &EvalContext,
    init: f64,
    op: impl Fn(f64, f64) -> f64,
) -> Option<Value> {
    let mut acc = init;
    for expr in &arr[1..] {
        acc = op(acc, dispatch::evaluate_expression(expr, ctx)?.as_f64()?);
    }
    Some(Value::Number(serde_json::Number::from_f64(acc)?))
}
