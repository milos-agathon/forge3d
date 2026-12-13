mod engine;
mod eval;
mod expr;
mod ops;
mod value;

use super::contract::{
    return_output_names, DimensionContract, EntryContract, InputContract, RangeContract,
};
use super::domain::Interval;
use engine::{Evaluator, FunctionRef};
use naga::Handle;
use value::Value;

#[derive(Debug)]
pub(super) struct Proof {
    pub alarms: Vec<ProofAlarm>,
}

#[derive(Debug)]
pub(super) struct ProofAlarm {
    pub line: usize,
    pub kind: &'static str,
    pub detail: String,
}

pub(super) fn prove_wgsl(
    source: &str,
    entry: &str,
    contract: &EntryContract,
) -> anyhow::Result<Proof> {
    let module = naga::front::wgsl::parse_str(source)?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)?;
    let function = module
        .entry_points
        .iter()
        .position(|candidate| candidate.name == entry)
        .map(FunctionRef::Entry)
        .or_else(|| {
            module
                .functions
                .iter()
                .find(|(_, candidate)| candidate.name.as_deref() == Some(entry))
                .map(|(handle, _)| FunctionRef::Regular(handle))
        })
        .ok_or_else(|| anyhow::anyhow!("Naga module has no function {entry:?}"))?;
    let root = function.function(&module);
    let args = crate::util::map_collect(root.arguments.iter(), |argument| {
        seed_value(
            &module,
            argument.ty,
            argument.name.as_deref().unwrap_or(""),
            contract,
            None,
        )
    });
    let initializer_evaluator = Evaluator {
        source,
        module: &module,
        info: &info,
        contract,
        alarms: Vec::new(),
    };
    let globals = crate::util::map_collect(module.global_variables.iter(), |(_, global)| {
        let name = global.name.as_deref().unwrap_or("");
        let fallback = || seed_value(&module, global.ty, name, contract, None);
        return_if!(contract.input(name).is_some() => fallback());
        match global
            .init
            .map(|initializer| initializer_evaluator.eval_const(initializer))
        {
            Some(value) if !matches!(value, Value::Opaque) => value,
            _ => fallback(),
        }
    });
    let arg_abs_min = crate::util::map_collect(root.arguments.iter(), |argument| {
        let name = argument.name.as_deref().unwrap_or("");
        contract.declared_abs_min(name)
    });
    let arg_norm_min = crate::util::map_collect(root.arguments.iter(), |argument| {
        let name = argument.name.as_deref().unwrap_or("");
        contract.declared_norm_min(name)
    });
    let mut evaluator = Evaluator {
        source,
        module: &module,
        info: &info,
        contract,
        alarms: Vec::new(),
    };
    let flow =
        evaluator.run_function(function, args, arg_abs_min, arg_norm_min, globals, vec![])?;
    check_return_outputs(&mut evaluator, function, &flow);
    check_global_outputs(&mut evaluator, &flow);
    Ok(Proof {
        alarms: evaluator.alarms,
    })
}

fn check_return_outputs(evaluator: &mut Evaluator<'_>, function: FunctionRef, flow: &engine::Flow) {
    let output_names = return_output_names(
        evaluator.module,
        function.function(evaluator.module),
        matches!(function, FunctionRef::Entry(_)),
    );
    return_if!(output_names.is_empty());
    for returned in &flow.returns {
        let_or!(Some(value) = &returned.value => continue);
        let values = match value {
            Value::Composite(values) if output_names.len() > 1 => values.as_slice(),
            value => std::slice::from_ref(value),
        };
        for (name, value) in output_names.iter().zip(values) {
            apply_if!(let Some(output) = name
                .as_deref()
                .and_then(|name| evaluator.contract.output(name)) =>
                check_output_range(evaluator, returned.line, output, value));
        }
    }
}

fn check_global_outputs(evaluator: &mut Evaluator<'_>, flow: &engine::Flow) {
    let states = flow
        .returns
        .iter()
        .map(|returned| (&returned.frame, returned.line))
        .chain(flow.normal.iter().map(|frame| (frame, 1)));
    for (frame, line) in states {
        for (index, (_, global)) in evaluator.module.global_variables.iter().enumerate() {
            apply_if!(let Some(output) = global
                .name
                .as_deref()
                .and_then(|name| evaluator.contract.output(name)) =>
                check_output_range(evaluator, line, output, &frame.globals[index]));
        }
    }
}

fn check_output_range(
    evaluator: &mut Evaluator<'_>,
    line: usize,
    output: &RangeContract,
    value: &Value,
) {
    apply_if!(!value.within_bounds(output.min, output.max, output.allow_nan) =>
        evaluator.push_alarm(
            line,
            "output_range",
            &format!(
                "{} value {value:?} is outside [{}, {}]",
                output.name, output.min, output.max
            ),
        ));
}

fn input_range(input: &InputContract) -> Option<(f32, f32)> {
    match input {
        InputContract::Value(range)
        | InputContract::Uniform(range)
        | InputContract::Texture { range, .. }
        | InputContract::Buffer { range, .. }
        | InputContract::BufferField(range) => Some((range.min, range.max)),
        _ => None,
    }
}

fn seed_value(
    module: &naga::Module,
    ty: Handle<naga::Type>,
    name: &str,
    contract: &EntryContract,
    inherited: Option<(f32, f32)>,
) -> Value {
    if let Some(input) = contract.input(name) {
        match input {
            InputContract::Texture { range, dimensions } => {
                let sample = match module.types[ty].inner {
                    naga::TypeInner::Image {
                        class:
                            naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Uint,
                                ..
                            },
                        ..
                    } => Value::integer_range(range.min as u32 as i64, range.max as u32 as i64)
                    .splat(naga::VectorSize::Quad),
                    naga::TypeInner::Image {
                        class:
                            naga::ImageClass::Sampled {
                                kind: naga::ScalarKind::Sint,
                                ..
                            },
                        ..
                    } => Value::integer_range(range.min as i32 as i64, range.max as i32 as i64)
                    .splat(naga::VectorSize::Quad),
                    naga::TypeInner::Image {
                        class: naga::ImageClass::Depth { .. },
                        ..
                    } => Value::Float(Interval::new(range.min, range.max)),
                    _ => Value::Float(Interval::new(range.min, range.max))
                        .splat(naga::VectorSize::Quad),
                };
                return Value::Image {
                    name: name.to_string(),
                    sample: Box::new(sample),
                    dimensions: texture_dimensions(contract, dimensions, 0.0),
                };
            }
            InputContract::Sampler(_) => return Value::Sampler,
            InputContract::Buffer { range, length } => {
                if let naga::TypeInner::Array { base, size, .. } = module.types[ty].inner {
                    let length = match (size, length) {
                        (naga::ArraySize::Constant(size), _) => Some(size.get() as u64),
                        (_, super::contract::BufferLength::Fixed(length)) => Some(*length as u64),
                        _ => None,
                    };
                    return Value::Array {
                        element: Box::new(seed_value(
                            module,
                            base,
                            &format!("{name}[]"),
                            contract,
                            Some((range.min, range.max)),
                        )),
                        length,
                    };
                }
            }
            _ => {}
        }
    }
    if let Some(output) = contract.output(name) {
        if let naga::TypeInner::Image {
            dim,
            arrayed,
            class,
        } = module.types[ty].inner
        {
            let scalar = Value::Float(Interval::new(output.min, output.max));
            let sample = match class {
                naga::ImageClass::Depth { .. } => scalar,
                _ => scalar.splat(naga::VectorSize::Quad),
            };
            return Value::Image {
                name: name.to_string(),
                sample: Box::new(sample),
                dimensions: output_dimensions(contract, name, dim, arrayed),
            };
        }
    }
    let range = contract.input(name).and_then(input_range).or(inherited);
    match &module.types[ty].inner {
        naga::TypeInner::Struct { members, .. } => Value::Composite(
            crate::util::map_collect(members.iter(), |member| {
                let member_name = member.name.as_deref().map_or_else(
                    || name.to_string(),
                    |member| {
                        select_value!(name.is_empty() =>
                            member.to_string(); otherwise format!("{name}.{member}"))
                    },
                );
                seed_value(module, member.ty, &member_name, contract, range)
            }),
        ),
        naga::TypeInner::Vector { size, scalar } => {
            let component_names = ["x", "y", "z", "w"];
            Value::Composite(
                component_names
                    .iter()
                    .take(value::lanes(*size))
                    .map(|component| {
                        let component_name = format!("{name}.{component}");
                        let component_range = contract
                            .input(&component_name)
                            .and_then(input_range)
                            .or(range);
                        match scalar.kind {
                            naga::ScalarKind::Float => Value::Float(
                                component_range.map_or_else(Interval::unknown, |(lo, hi)| {
                                    Interval::new(lo, hi)
                                }),
                            ),
                            naga::ScalarKind::Uint => Value::Int {
                                lo: component_range.map_or(0, |(lo, _)| lo.max(0.0) as i64),
                                hi: component_range.map_or(u32::MAX as i64, |(_, hi)| {
                                    hi.min(u32::MAX as f32) as i64
                                }),
                            },
                            naga::ScalarKind::Sint => Value::Int {
                                lo: component_range.map_or(i32::MIN as i64, |(lo, _)| {
                                    lo.max(i32::MIN as f32) as i64
                                }),
                                hi: component_range.map_or(i32::MAX as i64, |(_, hi)| {
                                    hi.min(i32::MAX as f32) as i64
                                }),
                            },
                            _ => Value::Opaque,
                        }
                    })
                    .collect(),
            )
        }
        _ => range.map_or_else(
            || Value::unknown(module, &module.types[ty].inner),
            |(lo, hi)| Value::from_range(module, ty, lo, hi),
        ),
    }
}

fn symbolic_dimension(contract: &EntryContract, symbol: &str, minimum: f32) -> (u64, u64) {
    contract
        .input(symbol)
        .and_then(input_range)
        .map_or((1, u32::MAX as u64), |(lo, hi)| {
            (lo.max(minimum) as u64, hi.max(minimum) as u64)
        })
}

fn texture_dimensions(
    contract: &EntryContract,
    dimensions: &[DimensionContract],
    minimum: f32,
) -> Vec<(u64, u64)> {
    crate::util::map_collect(dimensions.iter(), |dimension| match dimension {
        DimensionContract::Minimum(minimum) => (*minimum as u64, u32::MAX as u64),
        DimensionContract::Symbol(symbol) => symbolic_dimension(contract, symbol, minimum),
    })
}

fn output_dimensions(
    contract: &EntryContract,
    name: &str,
    dim: naga::ImageDimension,
    arrayed: bool,
) -> Vec<(u64, u64)> {
    for invariant in &contract.invariants {
        if let super::contract::InvariantContract::SameDimensions { left, right } = invariant {
            let other = select_value! {
                left == name => Some(right),
                right == name => Some(left);
                otherwise None,
            };
            apply_if! {
                let Some(InputContract::Texture { dimensions, .. }) = other.and_then(|other| contract.input(other)) =>
                    return texture_dimensions(contract, dimensions, 1.0),
            }
        }
        if let super::contract::InvariantContract::DimensionsCover {
            texture,
            width,
            height,
        } = invariant
        {
            return_if!(texture == name =>
                [width, height]
                .into_iter()
                .map(|symbol| symbolic_dimension(contract, symbol, 1.0))
                .collect());
        }
    }
    let spatial = match dim {
        naga::ImageDimension::D1 => 1,
        naga::ImageDimension::D2 => 2,
        naga::ImageDimension::D3 | naga::ImageDimension::Cube => 3,
    } + usize::from(arrayed);
    vec![(1, u32::MAX as u64); spatial]
}

#[cfg(test)]
mod tests;
