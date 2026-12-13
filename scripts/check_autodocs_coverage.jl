#!/usr/bin/env julia
# Lint:
# 1. Every src/**/*.jl file that contains a documented public symbol must be
#    reachable from some `@autodocs` `Pages = [...]` list (or, for module-only
#    docstrings, from a `@docs` block) under docs/src/. Documenter does not
#    warn when a file is omitted from a Pages list, so docstrings can silently
#    disappear from the rendered site.
# 2. Every statically exported symbol in src/**/*.jl (excluding symbols
#    re-exported from external/stdlib packages) must have a docstring defined
#    somewhere under src/.

using Printf

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const SRC_ROOT = joinpath(REPO_ROOT, "src")
const DOCS_SRC = joinpath(REPO_ROOT, "docs", "src")

"Recursively collect every .jl file under `dir`, returned as repo-relative paths with forward slashes."
function collect_jl_files(dir::AbstractString)
    out = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".jl") || continue
            abspath = joinpath(root, file)
            relpath_unix = replace(relpath(abspath, REPO_ROOT), Base.Filesystem.path_separator => "/")
            push!(out, relpath_unix)
        end
    end
    return sort(out)
end

"Extract the union of `Pages = [...]` entries across every `@autodocs` block in any docs/src/**/*.md."
function collect_autodocs_pages(dir::AbstractString)
    pages = Set{String}()
    isdir(dir) || return pages
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            text = read(joinpath(root, file), String)
            for m in eachmatch(r"@autodocs\b[^`]*?Pages\s*=\s*\[([^\]]*)\]"s, text)
                inside = m.captures[1]
                for entry in eachmatch(r"\"([^\"]+)\"", inside)
                    push!(pages, entry.captures[1])
                end
            end
        end
    end
    return pages
end

"Extract symbol names referenced in `@docs` blocks across docs/src/**/*.md."
function collect_explicit_doc_symbols(dir::AbstractString)
    syms = Set{Symbol}()
    isdir(dir) || return syms
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            text = read(joinpath(root, file), String)
            for m in eachmatch(r"```@docs\s*\n(.*?)```"s, text)
                for raw_line in split(m.captures[1], '\n')
                    line = strip(raw_line)
                    isempty(line) && continue
                    # Take trailing identifier before any signature `(`, e.g. `Tensor4all.SimpleTT` -> `:SimpleTT`
                    head = first(split(line, '('))
                    ident = last(split(strip(head), '.'))
                    Base.isidentifier(ident) && push!(syms, Symbol(ident))
                end
            end
        end
    end
    return syms
end

function _documented_target_info(target)
    if target isa Symbol
        return (target, :symbol)
    elseif !(target isa Expr)
        return nothing
    end

    if target.head in (:function, :(=)) && !isempty(target.args)
        lhs = target.args[1]
        if lhs isa Symbol && target.head === :function
            return (lhs, :function)
        end
        while lhs isa Expr && lhs.head === :where
            lhs = lhs.args[1]
        end
        if lhs isa Expr && lhs.head === :(::)
            lhs = lhs.args[1]
        end
        if lhs isa Expr && lhs.head === :call && !isempty(lhs.args)
            fn = lhs.args[1]
            if fn isa Symbol
                return (fn, :function)
            elseif fn isa Expr && fn.head === :curly && !isempty(fn.args) && fn.args[1] isa Symbol
                return (fn.args[1], :function)
            elseif fn isa Expr && fn.head === :(.) && length(fn.args) == 2 && fn.args[2] isa QuoteNode && fn.args[2].value isa Symbol
                return (fn.args[2].value, :function)
            end
        end
    elseif target.head === :struct && length(target.args) >= 2
        sig = target.args[2]
        while sig isa Expr && sig.head in (:<:, :curly)
            sig = sig.args[1]
        end
        sig isa Symbol && return (sig, :type)
    elseif target.head in (:abstract, :primitive) && !isempty(target.args)
        sig = target.args[1]
        while sig isa Expr && sig.head in (:<:, :curly)
            sig = sig.args[1]
        end
        sig isa Symbol && return (sig, :type)
    elseif target.head === :const && !isempty(target.args)
        rhs = target.args[1]
        if rhs isa Expr && rhs.head === :(=) && !isempty(rhs.args) && rhs.args[1] isa Symbol
            return (rhs.args[1], :const)
        end
    elseif target.head === :module && length(target.args) >= 2 && target.args[2] isa Symbol
        return (target.args[2], :module)
    elseif target.head === :macro && !isempty(target.args)
        sig = target.args[1]
        if sig isa Expr && sig.head === :call && !isempty(sig.args) && sig.args[1] isa Symbol
            return (sig.args[1], :macro)
        end
    end
    return nothing
end

function _is_external_import_path(mod_expr)
    mod_expr isa Expr && mod_expr.head === :(.) && !isempty(mod_expr.args) || return false
    return mod_expr.args[1] !== :.
end

function _walk_source_ast!(ex, exports::Vector{Symbol}, external_imports::Set{Symbol}, doc_nonmodule::Set{Symbol}, doc_modules::Set{Symbol})
    ex isa Expr || return nothing

    if ex.head === :export
        for arg in ex.args
            arg isa Symbol && push!(exports, arg)
        end
        return nothing
    elseif ex.head in (:using, :import)
        for arg in ex.args
            if arg isa Expr && arg.head === :(:) && length(arg.args) >= 2 && _is_external_import_path(arg.args[1])
                for item in arg.args[2:end]
                    if item isa Expr && item.head === :(.) && !isempty(item.args) && item.args[end] isa Symbol
                        push!(external_imports, item.args[end])
                    elseif item isa Expr && item.head === :as && length(item.args) == 2 && item.args[2] isa Symbol
                        push!(external_imports, item.args[2])
                    end
                end
            end
        end
        return nothing
    elseif ex.head === :macrocall && length(ex.args) >= 4 && ex.args[1] == GlobalRef(Core, Symbol("@doc"))
        info = _documented_target_info(ex.args[4])
        if info !== nothing
            name, kind = info
            if kind === :module
                push!(doc_modules, name)
            else
                push!(doc_nonmodule, name)
            end
        end
        _walk_source_ast!(ex.args[4], exports, external_imports, doc_nonmodule, doc_modules)
        return nothing
    end

    for arg in ex.args
        _walk_source_ast!(arg, exports, external_imports, doc_nonmodule, doc_modules)
    end
    return nothing
end

function parse_source_file(path::AbstractString)
    text = read(path, String)
    ast = Meta.parseall(text; filename=String(path))
    exports = Symbol[]
    external_imports = Set{Symbol}()
    doc_nonmodule = Set{Symbol}()
    doc_modules = Set{Symbol}()
    _walk_source_ast!(ast, exports, external_imports, doc_nonmodule, doc_modules)
    return (; exports, external_imports, doc_nonmodule, doc_modules)
end

function main()
    documented_pages = collect_autodocs_pages(DOCS_SRC)
    explicit_doc_syms = collect_explicit_doc_symbols(DOCS_SRC)
    src_files = collect_jl_files(SRC_ROOT)

    missing_pages = String[]
    all_documented_syms = Set{Symbol}()
    all_external_imports = Set{Symbol}()
    all_exports = Tuple{String,Symbol}[]

    for relpath_unix in src_files
        startswith(relpath_unix, "src/") || continue
        page_key = replace(relpath_unix, r"^src/" => "")
        parsed = parse_source_file(joinpath(REPO_ROOT, relpath_unix))

        union!(all_documented_syms, parsed.doc_nonmodule)
        union!(all_documented_syms, parsed.doc_modules)
        union!(all_external_imports, parsed.external_imports)
        for sym in parsed.exports
            push!(all_exports, (relpath_unix, sym))
        end

        has_public_nonmodule = any(sym -> !startswith(String(sym), "_"), parsed.doc_nonmodule)
        has_uncovered_module = any(
            sym -> !startswith(String(sym), "_") && !(sym in explicit_doc_syms),
            parsed.doc_modules,
        )

        if !(page_key in documented_pages) && (has_public_nonmodule || has_uncovered_module)
            push!(missing_pages, page_key)
        end
    end

    undocumented_exports = Tuple{String,Symbol}[]
    seen_undoc = Set{Tuple{String,Symbol}}()
    for (file, sym) in all_exports
        sym in all_documented_syms && continue
        sym in all_external_imports && continue
        pair = (file, sym)
        if !(pair in seen_undoc)
            push!(seen_undoc, pair)
            push!(undocumented_exports, pair)
        end
    end

    has_error = false
    if !isempty(missing_pages)
        has_error = true
        println("ERROR: the following source files have public docstrings that no @autodocs Pages list reaches.")
        println("Add each path to the appropriate @autodocs block in docs/src/api.md (or another docs/src/*.md).")
        println()
        for path in missing_pages
            @printf("  - %s\n", path)
        end
        println()
        println("If a file is intentionally internal, give its public symbols leading underscores or omit their docstrings.")
    end

    if !isempty(undocumented_exports)
        has_error = true
        println("ERROR: the following exported symbols do not have a docstring under src/:")
        println()
        for (file, sym) in undocumented_exports
            @printf("  - %s (%s)\n", sym, file)
        end
        println()
        println("Add a concise docstring for every exported type, function, constant, and module.")
    end

    if !has_error
        println("OK: every src/ file with a documented public symbol is reachable from docs/src/ and every exported symbol has a docstring.")
        return 0
    end

    return 1
end

exit(main())
