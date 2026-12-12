use super::*;

pub(super) fn eval_logical_group(
    arr: &[Value],
    ctx: &EvalContext,
    short_circuit_value: bool,
) -> Option<Value> {
    for expr in &arr[1..] {
        let value = dispatch::evaluate_expression(expr, ctx)?;
        return_if!(value.as_bool().unwrap_or(false) == short_circuit_value =>
            Some(Value::Bool(short_circuit_value)));
    }
    Some(Value::Bool(!short_circuit_value))
}

pub(super) fn eval_not(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    let val = dispatch::evaluate_expression(arr.get(1)?, ctx)?;
    Some(Value::Bool(!val.as_bool().unwrap_or(false)))
}
