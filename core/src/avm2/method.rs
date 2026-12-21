//! AVM2 methods

use crate::avm2::Multiname;
use crate::avm2::activation::Activation;
use crate::avm2::class::Class;
use crate::avm2::error::{
    Error, Error1014Type, make_error_1014, make_error_1027, make_error_1079, make_error_1107,
};
use crate::avm2::function::FunctionArgs;
use crate::avm2::object::{ClassObject, FunctionObject};
use crate::avm2::script::TranslationUnit;
use crate::avm2::value::{Value, ValueKey, abc_default_value};
use crate::avm2::verify::VerifiedMethodInfo;
use crate::context::UpdateContext;
use crate::string::AvmString;
use crate::tag_utils::SwfMovie;
use gc_arena::barrier::{Write, unlock};
use gc_arena::collect::Trace;
use gc_arena::lock::{OnceLock, RefLock};
use gc_arena::{Collect, Finalization, Gc, GcWeak};
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use swf::avm2::types::{
    AbcFile, Index, Method as AbcMethod, MethodBody as AbcMethodBody,
    MethodFlags as AbcMethodFlags, MethodParam as AbcMethodParam,
};

/// Represents a function defined in Ruffle's code.
///
/// Parameters are as follows:
///
///  * The AVM2 runtime
///  * The current `this` object
///  * The arguments this function was called with
///
/// Native functions are allowed to return a Value or an Error.
pub type NativeMethodImpl = for<'gc> fn(
    &mut Activation<'_, 'gc>,
    Value<'gc>,
    FunctionArgs<'_, 'gc>,
) -> Result<Value<'gc>, Error<'gc>>;

/// Configuration of a single parameter of a method,
/// with the parameter's type resolved.
#[derive(Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct ResolvedParamConfig<'gc> {
    /// The type of the parameter.
    pub param_type: Option<Class<'gc>>,

    /// The default value for this parameter.
    pub default_value: Option<Value<'gc>>,
}

/// Configuration of a single parameter of a method.
#[derive(Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct ParamConfig<'gc> {
    /// The name of the type of the parameter.
    pub param_type_name: Option<Gc<'gc, Multiname<'gc>>>,

    /// The default value for this parameter.
    pub default_value: Option<Value<'gc>>,
}

impl<'gc> ParamConfig<'gc> {
    fn from_abc_param(
        config: &AbcMethodParam,
        txunit: TranslationUnit<'gc>,
        activation: &mut Activation<'_, 'gc>,
    ) -> Result<Self, Error<'gc>> {
        let param_type_name = txunit.pool_multiname_static_any(activation, config.kind)?;

        let default_value = if let Some(dv) = config.default_value {
            Some(abc_default_value(txunit, dv, activation)?)
        } else {
            None
        };

        Ok(Self {
            param_type_name,
            default_value,
        })
    }

    pub fn optional(
        param_type_name: Option<Gc<'gc, Multiname<'gc>>>,
        default_value: impl Into<Value<'gc>>,
    ) -> Self {
        Self {
            param_type_name,
            default_value: Some(default_value.into()),
        }
    }
}

/// Represents a reference to an AVM2 method and body.
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct Method<'gc>(Gc<'gc, MethodData<'gc>>);

/// Weak reference to a [`Method`], tracked by `Avm2` for ephemeron cleanup of `bound_methods`.
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct MethodWeak<'gc>(pub GcWeak<'gc, MethodData<'gc>>);

/// Finds whether a traced value holds any `Gc` allocation (e.g. `Object` or dynamic `AvmString`).
struct HasGc(bool);

impl<'gc> Trace<'gc> for HasGc {
    fn trace_gc(&mut self, _gc: Gc<'gc, ()>) {
        self.0 = true;
    }

    fn trace_gc_weak(&mut self, _gc: GcWeak<'gc, ()>) {}
}

/// Finds whether any `Gc` traced through a key is dead (unmarked) after marking.
struct DeadCheck<'a, 'gc> {
    fc: &'a Finalization<'gc>,
    dead: bool,
}

impl<'gc> Trace<'gc> for DeadCheck<'_, 'gc> {
    fn trace_gc(&mut self, gc: Gc<'gc, ()>) {
        self.dead |= Gc::is_dead(self.fc, gc);
    }

    fn trace_gc_weak(&mut self, _gc: GcWeak<'gc, ()>) {}
}

/// Marks every unmarked `Gc` traced through a value as reachable again.
struct Revive<'a, 'gc> {
    fc: &'a Finalization<'gc>,
    revived: bool,
}

impl<'gc> Trace<'gc> for Revive<'_, 'gc> {
    fn trace_gc(&mut self, gc: Gc<'gc, ()>) {
        if Gc::is_dead(self.fc, gc) {
            Gc::resurrect(self.fc, gc);
            self.revived = true;
        }
    }

    fn trace_gc_weak(&mut self, _gc: GcWeak<'gc, ()>) {}
}

fn is_weak_key<'gc>(key: &ValueKey<'gc>) -> bool {
    match key.0 {
        Value::Object(_) => true,
        Value::String(s) => {
            let mut has = HasGc(false);
            s.trace(&mut has);
            has.0
        }
        _ => false,
    }
}

fn key_is_dead<'gc>(fc: &Finalization<'gc>, key: &ValueKey<'gc>) -> bool {
    let mut check = DeadCheck { fc, dead: false };
    key.trace(&mut check);
    check.dead
}

pub struct MethodData<'gc> {
    /// The translation unit this function was defined in.
    txunit: TranslationUnit<'gc>,

    /// The underlying ABC file of the above translation unit.
    abc: Rc<AbcFile>,

    /// The ABC method this function uses.
    abc_method: u32,

    /// The ABC method body this function uses.
    abc_method_body: Option<u32>,

    method_kind: MethodKind<'gc>,

    /// The parameter signature of this method.
    signature: Vec<ParamConfig<'gc>>,

    /// The return type of this method, or None if the method does not coerce
    /// its return value.
    return_type: Option<Gc<'gc, Multiname<'gc>>>,

    /// The resolved signature and return type.
    resolved_info: OnceLock<ResolvedMethodInfo<'gc>>,

    /// The class that this method is bound to.
    association: OnceLock<MethodAssociation<'gc>>,

    /// Bound methods associated with this `Method`.
    ///
    /// GC-managed keys (`Object` and dynamic `AvmString`) are treated as ephemerons: they are
    /// not traced during normal marking, and are revived (if the receiver key is live) or
    /// removed (if the receiver key is dead) during `Player::finalize_marked` before sweeping.
    bound_methods: RefLock<HashMap<ValueKey<'gc>, FunctionObject<'gc>>>,

    /// Whether this `Method` is currently registered in `Avm2::bound_method_caches`.
    registered_bound_cache: Cell<bool>,

    /// Whether or not this method was declared as a free-standing function.
    ///
    /// A free-standing function corresponds to the `Function` trait type, and
    /// is instantiated with the `newfunction` opcode.
    is_function: bool,

    /// Whether or not this method substitutes Undefined for missing arguments.
    ///
    /// This is true when the method is a free-standing function and none of the
    /// declared arguments have a type or a default value.
    is_unchecked: bool,
}

// SAFETY: Every GC field of `MethodData` is traced here, except GC-managed entries in
// `bound_methods`, which are finalized as ephemerons (revived when their key is live, or removed
// before sweeping when their key is dead) by `Method::finalize_bound_methods` inside
// `Player::finalize_marked`. Non-GC primitive keys are traced strongly.
unsafe impl<'gc> Collect<'gc> for MethodData<'gc> {
    fn trace<T: Trace<'gc>>(&self, cc: &mut T) {
        cc.trace(&self.txunit);
        cc.trace(&self.method_kind);
        cc.trace(&self.signature);
        cc.trace(&self.return_type);
        cc.trace(&self.resolved_info);
        cc.trace(&self.association);
        for (key, func) in self.bound_methods.borrow().iter() {
            if !is_weak_key(key) {
                cc.trace(key);
                cc.trace(func);
            }
        }
    }
}

impl PartialEq for Method<'_> {
    fn eq(&self, other: &Self) -> bool {
        Gc::ptr_eq(self.0, other.0)
    }
}

impl core::fmt::Debug for Method<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> Result<(), std::fmt::Error> {
        f.debug_struct("Method")
            .field("ptr", &Gc::as_ptr(self.0))
            .finish()
    }
}

impl<'gc> Method<'gc> {
    /// Construct a `Method` from an `AbcFile` and method index.
    pub fn from_method_index(
        txunit: TranslationUnit<'gc>,
        abc_method: Index<AbcMethod>,
        is_function: bool,
        activation: &mut Activation<'_, 'gc>,
    ) -> Result<Self, Error<'gc>> {
        let method_index = abc_method.0 as usize;
        let abc = txunit.abc();

        let Some(method) = abc.methods.get(method_index) else {
            return Err(make_error_1027(
                activation,
                abc_method,
                abc.methods.len() as u32,
            ));
        };

        let mut signature = Vec::new();
        for param in &method.params {
            signature.push(ParamConfig::from_abc_param(param, txunit, activation)?);
        }

        let return_type = txunit.pool_multiname_static_any(activation, method.return_type)?;

        let abc_method_body = method.body.map(|b| b.0);

        let mut all_params_unchecked = true;
        for param in &signature {
            if param.param_type_name.is_some() || param.default_value.is_some() {
                all_params_unchecked = false;
            }
        }

        let mut native_info = None;
        if method.flags.contains(AbcMethodFlags::NATIVE) {
            if txunit.domain().is_playerglobals_domain(activation.avm2()) {
                let native_method = activation.avm2().native_method_table[method_index]
                    .expect("Native method table is generated from playerglobals");

                let fast_call = activation
                    .avm2()
                    .native_fast_call_list
                    .contains(&method_index);

                native_info = Some((native_method, fast_call));
            } else {
                // Native method in non-playerglobals code throws an error
                return Err(make_error_1079(activation));
            }
        }

        let method_kind = if let Some((native_method, fast_call)) = native_info {
            MethodKind::Native {
                native_method,
                fast_call,
            }
        } else {
            MethodKind::Bytecode {
                verified_info: OnceLock::new(),
            }
        };

        Ok(Self(Gc::new(
            activation.gc(),
            MethodData {
                txunit,
                abc: txunit.abc(),
                abc_method: abc_method.0,
                abc_method_body,
                method_kind,
                signature,
                return_type,
                resolved_info: OnceLock::new(),
                association: OnceLock::new(),
                bound_methods: RefLock::new(HashMap::new()),
                registered_bound_cache: Cell::new(false),
                is_function,
                is_unchecked: is_function && all_params_unchecked,
            },
        )))
    }

    /// Get the underlying ABC file.
    pub fn abc(self) -> Rc<AbcFile> {
        self.0.txunit.abc()
    }

    /// Get the underlying translation unit this method was defined in.
    pub fn translation_unit(self) -> TranslationUnit<'gc> {
        self.0.txunit
    }

    pub fn abc_method_index(self) -> u32 {
        self.0.abc_method
    }

    /// Get a reference to the ABC method entry this refers to.
    pub fn method(&self) -> &AbcMethod {
        &self.0.abc.methods[self.0.abc_method as usize]
    }

    /// Get a reference to the SwfMovie this method came from.
    pub fn owner_movie(self) -> SwfMovie<'gc> {
        self.0.txunit.movie()
    }

    /// Get a reference to the ABC method body entry this refers to.
    ///
    /// Some methods do not have bodies; this returns `None` in that case.
    pub fn body(&self) -> Option<&AbcMethodBody> {
        if let Some(abc_method_body) = self.0.abc_method_body {
            self.0.abc.method_bodies.get(abc_method_body as usize)
        } else {
            None
        }
    }

    #[inline]
    pub fn verify(self, activation: &mut Activation<'_, 'gc>) -> Result<(), Error<'gc>> {
        // TODO: avmplus seems to eagerly verify some methods

        match &self.0.method_kind {
            MethodKind::Bytecode { verified_info } if verified_info.get().is_none() => {
                let info = crate::avm2::verify::verify_method(activation, self)?;

                Gc::write(activation.gc(), self.0);

                // SAFETY: We just triggered a write barrier on the Gc.
                let verified_info = unsafe { Write::assume(verified_info) };
                let _ = verified_info.unlock().set(info);

                Ok(())
            }
            MethodKind::Bytecode { .. } | MethodKind::Native { .. } => Ok(()),
        }
    }

    /// Get the list of method params for this method.
    pub fn signature(&self) -> &[ParamConfig<'gc>] {
        &self.0.signature
    }

    pub fn resolved_param_config(&self) -> &[ResolvedParamConfig<'gc>] {
        &self.0.resolved_info.get().unwrap().param_config
    }

    pub fn resolved_return_type(self) -> Option<Class<'gc>> {
        self.0.resolved_info.get().unwrap().return_type
    }

    pub fn get_verified_info(&self) -> &VerifiedMethodInfo<'gc> {
        match &self.0.method_kind {
            MethodKind::Bytecode { verified_info } => verified_info.get().unwrap(),
            _ => panic!("get_verified_info should be called on a bytecode method"),
        }
    }

    /// Resolve the classes used in this method's signature and return type.
    #[inline(never)]
    pub fn resolve_info(self, activation: &mut Activation<'_, 'gc>) -> Result<(), Error<'gc>> {
        if self.0.resolved_info.get().is_some() {
            return Ok(());
        }

        let param_config = resolve_param_config(activation, self.signature())?;
        let return_type = resolve_return_type(activation, self.return_type())?;

        let resolved_info = ResolvedMethodInfo {
            param_config,
            return_type,
        };

        let _ = unlock!(
            Gc::write(activation.gc(), self.0),
            MethodData,
            resolved_info
        )
        .set(resolved_info);

        Ok(())
    }

    /// Get the name of this method.
    pub fn method_name(&self) -> Option<Cow<'_, str>> {
        let name_index = self.method().name.0 as usize;
        if name_index == 0 {
            return None;
        }

        Some(
            self.0
                .abc
                .constant_pool
                .strings
                .get(name_index - 1)
                .map(|s| String::from_utf8_lossy(s))
                .unwrap_or(Cow::Borrowed("")),
        )
    }

    /// Determine if a given method is variadic.
    ///
    /// Variadic methods shove excess parameters into a final register.
    pub fn is_variadic(self) -> bool {
        self.method()
            .flags
            .intersects(AbcMethodFlags::NEED_ARGUMENTS | AbcMethodFlags::NEED_REST)
    }

    /// Check if this method needs `arguments`.
    pub fn needs_arguments_object(self) -> bool {
        self.method().flags.contains(AbcMethodFlags::NEED_ARGUMENTS)
    }

    /// Check if this method sets the default XML namespace (uses dxns/dxnslate opcodes).
    /// Methods with this flag are allowed to use the dxns and dxnslate opcodes.
    pub fn sets_dxns(self) -> bool {
        self.method().flags.contains(AbcMethodFlags::SET_DXNS)
    }

    pub fn method_kind(&self) -> &MethodKind<'gc> {
        &self.0.method_kind
    }

    pub fn return_type(self) -> Option<Gc<'gc, Multiname<'gc>>> {
        self.0.return_type
    }

    /// Get the bound class that this method has been associated with, or
    /// `None` if the method is associated as freestanding. This method will
    /// panic if the method has not been associated yet.
    pub fn bound_class(self) -> Option<Class<'gc>> {
        self.method_association()
            .expect("Association should be initialized")
            .bound_class()
    }

    /// Get the superclass object used when this method is invoked using the
    /// `callstatic` op.
    pub fn default_superclass_object(self) -> Option<ClassObject<'gc>> {
        self.method_association()
            .expect("Association should be initialized")
            .default_superclass_object()
    }

    /// Returns true if this method should be run in "interpreter mode". This
    /// method will panic if the method has not been associated yet.
    pub fn is_interpreted(self) -> bool {
        self.method_association()
            .expect("Association should be initialized")
            .is_interpreted()
    }

    /// Get the `MethodAssociation` that this method is associated with, or
    /// `None` if this method has not been associated yet.
    pub fn method_association(self) -> Option<MethodAssociation<'gc>> {
        self.0.association.get().copied()
    }

    /// Mark this method as associated with the given `MethodAssociation`.
    pub fn associate(
        self,
        activation: &mut Activation<'_, 'gc>,
        new_association: MethodAssociation<'gc>,
    ) -> Result<(), Error<'gc>> {
        // It is valid to associate a method if either:
        //   1. It has not been associated yet
        //   2. It has already been associated with a `bound_class` that is the
        //      same as the `bound_class` of the new association

        if let Some(association) = self.0.association.get() {
            // `is_interpreted` does not matter and is not changed

            // Ensure the bound class matches
            if association.bound_class != new_association.bound_class {
                return Err(make_error_1107(activation));
            }
        } else {
            let write = Gc::write(activation.gc(), self.0);
            let _ = unlock!(write, MethodData, association).set(new_association);
        }

        Ok(())
    }

    /// Check that this method has been associated as bound to a class. If it
    /// isn't, return a VerifyError.
    pub fn check_classbound(self, activation: &mut Activation<'_, 'gc>) -> Result<(), Error<'gc>> {
        let has_bound_class = self
            .0
            .association
            .get()
            .is_some_and(|a| a.bound_class.is_some());

        if !has_bound_class {
            Err(make_error_1107(activation))
        } else {
            Ok(())
        }
    }

    pub fn downgrade(self) -> MethodWeak<'gc> {
        MethodWeak(Gc::downgrade(self.0))
    }

    pub fn from_weak(weak: MethodWeak<'gc>, fc: &Finalization<'gc>) -> Option<Self> {
        if weak.0.is_dead(fc) {
            None
        } else {
            weak.0.upgrade(fc).map(Self)
        }
    }

    /// Returns the cached bound `FunctionObject` for `receiver`, or creates and caches one.
    /// GC-managed receivers are held as ephemerons so they are collected once unreferenced.
    pub fn get_or_init_bound_method(
        self,
        context: &mut UpdateContext<'gc>,
        receiver: Value<'gc>,
        make: impl FnOnce(&mut UpdateContext<'gc>) -> FunctionObject<'gc>,
    ) -> FunctionObject<'gc> {
        let key = ValueKey(receiver);
        if let Some(&existing) = self.0.bound_methods.borrow().get(&key) {
            return existing;
        }
        let func = make(context);
        let weak_key = is_weak_key(&key);
        let inserted = *unlock!(Gc::write(context.gc(), self.0), MethodData, bound_methods)
            .borrow_mut()
            .entry(key)
            .or_insert(func);
        if weak_key && !self.0.registered_bound_cache.replace(true) {
            context.avm2.register_bound_method_cache(self);
        }
        inserted
    }

    /// Ephemeron step for `bound_methods`, run once marking is complete.
    ///
    /// Keeps each bound `FunctionObject` alive while its receiver key is reachable (so weak
    /// event listeners bound to live receivers continue firing), and removes entries whose
    /// receiver key is dead once `remove_dead` is true so dead receivers (and their bound
    /// closures, display subtrees, and GPU caches) are collected.
    pub fn finalize_bound_methods(self, fc: &Finalization<'gc>, remove_dead: bool) -> bool {
        let mut revived = false;
        let mut has_dead = false;
        for (key, func) in self.0.bound_methods.borrow().iter() {
            if !is_weak_key(key) {
                continue;
            }
            if key_is_dead(fc, key) {
                has_dead = true;
            } else {
                let mut revive = Revive { fc, revived: false };
                func.trace(&mut revive);
                revived |= revive.revived;
            }
        }
        if remove_dead && !revived && has_dead {
            // SAFETY: entries are only removed, no `Gc` pointer is adopted, so no write barrier
            // is needed (and none may be set off while finalizing).
            let mut map = unsafe { Gc::as_ref(self.0).bound_methods.as_ref_cell() }.borrow_mut();
            map.retain(|key, _| !is_weak_key(key) || !key_is_dead(fc, key));
            if map.capacity() > 64 && map.len() * 4 < map.capacity() {
                let target = map.len().max(16);
                map.shrink_to(target);
            }
        }
        revived
    }

    /// Returns whether this method still holds any GC-keyed bound methods; clears its
    /// registration flag when empty so it can be pruned from `Avm2::bound_method_caches`.
    pub fn retain_bound_cache_registration(self) -> bool {
        let has_weak = self
            .0
            .bound_methods
            .borrow()
            .keys()
            .any(is_weak_key);
        if !has_weak {
            self.0.registered_bound_cache.set(false);
        }
        has_weak
    }

    pub fn is_function(self) -> bool {
        self.0.is_function
    }

    /// Determine if a given method is unchecked.
    ///
    /// A method is unchecked if both of the following are true:
    ///
    ///  * The method was declared as a free-standing function
    ///  * The function's parameters have no declared types or default values
    pub fn is_unchecked(self) -> bool {
        self.0.is_unchecked
    }
}

/// Represents info for either a bytecode or native method
#[derive(Collect)]
#[collect(no_drop)]
pub enum MethodKind<'gc> {
    Bytecode {
        verified_info: OnceLock<VerifiedMethodInfo<'gc>>,
    },
    Native {
        #[collect(require_static)]
        native_method: NativeMethodImpl,
        fast_call: bool,
    },
}

/// The info this method is associated with. This includes the bound Class and
/// whether the method should be run in interpreter mode. The association is
/// used to ensure that, for example, a SWF cannot use `newfunction` to create
/// a freestanding function for a method that is also class-bound, as this would
/// break the verifier/optimizer. TODO: Add the ScopeChain to this struct
#[derive(Clone, Collect, Copy)]
#[collect(no_drop)]
pub struct MethodAssociation<'gc> {
    /// The class this method is bound to. Once set, this cannot be changed.
    /// The method may only be called with a receiver that is an instance of
    /// this class.
    bound_class: Option<Class<'gc>>,

    /// The superclass of the first ClassObject that this method was used in.
    /// One method can be used in multiple ClassObjects, as long as they are all
    /// derived from the same Class. Using the `callstatic` op on such a method
    /// will call the method using the superclass object of the first
    /// ClassObject that this method was used in.
    ///
    /// NOTE: This field is specifically for supporting the `callstatic` op. All
    /// other ways to call this method will use the "correct" superclass object,
    /// rather than this "default" one.
    default_superclass_object: Option<ClassObject<'gc>>,

    /// Whether this method should be run in "interpreter mode" (as opposed to
    /// "JIT mode"). Most methods run in "JIT mode", except for class
    /// initializer and script initializer methods, which always run in
    /// "interpreter mode". See `Activation.is_interpreter` for more information.
    is_interpreted: bool,
}

impl<'gc> MethodAssociation<'gc> {
    pub fn freestanding() -> Self {
        Self {
            bound_class: None,
            // TODO seems like this should be `Object`?
            default_superclass_object: None,
            is_interpreted: false,
        }
    }

    pub fn classbound(
        bound_class: Class<'gc>,
        default_superclass_object: Option<ClassObject<'gc>>,
        is_interpreted: bool,
    ) -> Self {
        Self {
            bound_class: Some(bound_class),
            default_superclass_object,
            is_interpreted,
        }
    }

    pub fn bound_class(self) -> Option<Class<'gc>> {
        self.bound_class
    }

    pub fn default_superclass_object(self) -> Option<ClassObject<'gc>> {
        self.default_superclass_object
    }

    pub fn is_interpreted(self) -> bool {
        self.is_interpreted
    }
}

/// The resolved parameters and return type of a method.
#[derive(Collect)]
#[collect(no_drop)]
struct ResolvedMethodInfo<'gc> {
    param_config: Vec<ResolvedParamConfig<'gc>>,
    return_type: Option<Class<'gc>>,
}

fn resolve_param_config<'gc>(
    activation: &mut Activation<'_, 'gc>,
    param_config: &[ParamConfig<'gc>],
) -> Result<Vec<ResolvedParamConfig<'gc>>, Error<'gc>> {
    let mut resolved_param_config = Vec::new();

    for param in param_config {
        let resolved_class = if let Some(param_type_name) = param.param_type_name {
            if param_type_name.has_lazy_component() {
                return Err(make_error_1014(
                    activation,
                    Error1014Type::VerifyError,
                    AvmString::new_utf8(activation.gc(), "[]"),
                ));
            }

            Some(
                activation
                    .domain()
                    .get_class(activation.context, &param_type_name)
                    .ok_or_else(|| {
                        make_error_1014(
                            activation,
                            Error1014Type::VerifyError,
                            param_type_name.to_qualified_name(activation.gc()),
                        )
                    })?,
            )
        } else {
            None
        };

        resolved_param_config.push(ResolvedParamConfig {
            param_type: resolved_class,
            default_value: param.default_value,
        });
    }

    Ok(resolved_param_config)
}

fn resolve_return_type<'gc>(
    activation: &mut Activation<'_, 'gc>,
    return_type: Option<Gc<'gc, Multiname<'gc>>>,
) -> Result<Option<Class<'gc>>, Error<'gc>> {
    if let Some(return_type) = return_type {
        if return_type.has_lazy_component() {
            return Err(make_error_1014(
                activation,
                Error1014Type::VerifyError,
                AvmString::new_utf8(activation.gc(), "[]"),
            ));
        }

        Ok(Some(
            activation
                .domain()
                .get_class(activation.context, &return_type)
                .ok_or_else(|| {
                    make_error_1014(
                        activation,
                        Error1014Type::VerifyError,
                        return_type.to_qualified_name(activation.gc()),
                    )
                })?,
        ))
    } else {
        Ok(None)
    }
}
