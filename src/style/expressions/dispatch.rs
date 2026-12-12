use super::*;

pub fn evaluate_expression(expr: &Value, ctx: &EvalContext) -> Option<Value> {
    match expr {
        Value::Array(arr) => evaluate_array_expression(arr, ctx),
        _ => Some(expr.clone()),
    }
}

fn evaluate_array_expression(arr: &[Value], ctx: &EvalContext) -> Option<Value> {
    let op = arr.first()?.as_str()?;

    match op {
        "get" => property::eval_get(arr, ctx),
        "has" => property::eval_has(arr, ctx),
        "at" => property::eval_at(arr, ctx),
        "length" => property::eval_length(arr, ctx),
        "interpolate" | "interpolate-hcl" | "interpolate-lab" => {
            control::eval_interpolate(arr, ctx)
        }
        "step" => control::eval_step(arr, ctx),
        "match" => control::eval_match(arr, ctx),
        "case" => control::eval_case(arr, ctx),
        "coalesce" => control::eval_coalesce(arr, ctx),
        "==" | "!=" => comparison::eval_equality(arr, ctx, op == "=="),
        "<" => comparison::compare_numbers(arr, ctx, |a, b| a < b),
        "<=" => comparison::compare_numbers(arr, ctx, |a, b| a <= b),
        ">" => comparison::compare_numbers(arr, ctx, |a, b| a > b),
        ">=" => comparison::compare_numbers(arr, ctx, |a, b| a >= b),
        "all" | "any" => logic::eval_logical_group(arr, ctx, op == "any"),
        "!" => logic::eval_not(arr, ctx),
        "+" => math::reduce_numbers(arr, ctx, 0.0, |a, b| a + b),
        "-" => math::eval_sub(arr, ctx),
        "*" => math::reduce_numbers(arr, ctx, 1.0, |a, b| a * b),
        "/" => math::eval_div(arr, ctx),
        "%" => math::eval_mod(arr, ctx),
        "^" => math::eval_pow(arr, ctx),
        "abs" => math::unary_number(arr, ctx, f64::abs),
        "ceil" => math::unary_number(arr, ctx, f64::ceil),
        "floor" => math::unary_number(arr, ctx, f64::floor),
        "round" => math::unary_number(arr, ctx, f64::round),
        "min" => math::reduce_numbers(arr, ctx, f64::MAX, f64::min),
        "max" => math::reduce_numbers(arr, ctx, f64::MIN, f64::max),
        "ln" => math::unary_number(arr, ctx, f64::ln),
        "log10" => math::unary_number(arr, ctx, f64::log10),
        "log2" => math::unary_number(arr, ctx, f64::log2),
        "sin" => math::unary_number(arr, ctx, f64::sin),
        "cos" => math::unary_number(arr, ctx, f64::cos),
        "tan" => math::unary_number(arr, ctx, f64::tan),
        "sqrt" => math::unary_number(arr, ctx, f64::sqrt),
        "concat" => strings::eval_concat(arr, ctx),
        "downcase" => strings::eval_string_case(arr, ctx, str::to_lowercase),
        "upcase" => strings::eval_string_case(arr, ctx, str::to_uppercase),
        "to-number" => strings::eval_to_number(arr, ctx),
        "to-string" => strings::eval_to_string(arr, ctx),
        "to-boolean" => strings::eval_to_boolean(arr, ctx),
        "to-color" => strings::eval_to_color(arr, ctx),
        "typeof" => strings::eval_typeof(arr, ctx),
        "rgb" => strings::eval_rgb(arr, ctx),
        "rgba" => strings::eval_rgba(arr, ctx),
        "zoom" => Some(Value::Number(serde_json::Number::from_f64(ctx.zoom)?)),
        "geometry-type" => ctx.geometry_type.map(|s| Value::String(s.to_string())),
        "literal" => arr.get(1).cloned(),
        _ => None,
    }
}

pub fn evaluate_color(expr: &Value, ctx: &EvalContext) -> Option<[f32; 4]> {
    let result = evaluate_expression(expr, ctx)?;

    match &result {
        Value::String(s) => strings::parse_color_to_array(s),
        Value::Array(arr) if arr.len() >= 3 => {
            let r = arr[0].as_f64()? as f32;
            let g = arr[1].as_f64()? as f32;
            let b = arr[2].as_f64()? as f32;
            let a = arr.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            Some([r, g, b, a])
        }
        _ => None,
    }
}

pub fn evaluate_number(expr: &Value, ctx: &EvalContext) -> Option<f64> {
    evaluate_expression(expr, ctx)?.as_f64()
}
