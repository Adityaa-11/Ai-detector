-- ContentVerify schema.
--
-- Trust model: browsers may only read (and delete) their own rows, through RLS.
-- Everything that affects money or quotas goes through the app_* functions, which
-- are SECURITY DEFINER and refuse to run without APP_SERVER_KEY. Only its SHA-256
-- is stored here, so neither the publishable key nor a database leak grants access.

create schema if not exists app_private;
revoke all on schema app_private from public, anon, authenticated;

create table app_private.server_key (
  id boolean primary key default true check (id),
  sha256 text not null
);

create table app_private.usage (
  subject text not null,             -- 'u:<user id>', 'a:<visitor hash>' or 'ip:<ip hash>'
  period date not null,              -- first day of the month, UTC
  words integer not null default 0 check (words >= 0),
  primary key (subject, period)
);

create table app_private.hits (
  subject text not null,
  minute timestamptz not null,
  count integer not null default 0,
  primary key (subject, minute)
);

create table public.subscriptions (
  user_id uuid primary key references auth.users (id) on delete cascade,
  stripe_customer_id text unique,
  stripe_subscription_id text unique,
  plan text not null default 'free' check (plan in ('free', 'premium', 'pro')),
  status text not null default 'none',
  billing_interval text check (billing_interval in ('month', 'year')),
  current_period_end timestamptz,
  cancel_at_period_end boolean not null default false,
  updated_at timestamptz not null default now()
);

create table public.scans (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  created_at timestamptz not null default now(),
  title text not null,
  words integer not null,
  score real not null,
  verdict text not null
);
create index scans_user_created on public.scans (user_id, created_at desc);

alter table app_private.server_key enable row level security;
alter table app_private.usage enable row level security;
alter table app_private.hits enable row level security;
alter table public.subscriptions enable row level security;
alter table public.scans enable row level security;

revoke all on public.subscriptions, public.scans from anon, authenticated;
grant select on public.subscriptions to authenticated;
grant select, delete on public.scans to authenticated;

create policy "read own subscription" on public.subscriptions
  for select to authenticated using (user_id = (select auth.uid()));
create policy "read own scans" on public.scans
  for select to authenticated using (user_id = (select auth.uid()));
create policy "delete own scans" on public.scans
  for delete to authenticated using (user_id = (select auth.uid()));

create function app_private.check_key(p_key text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  if p_key is null or not exists (
    select 1 from app_private.server_key
    where sha256 = encode(pg_catalog.sha256(convert_to(p_key, 'UTF8')), 'hex')
  ) then
    raise exception 'forbidden' using errcode = '42501';
  end if;
end $$;

create function app_private.this_month() returns date
language sql stable set search_path = '' as
$$ select date_trunc('month', now() at time zone 'utc')::date $$;

-- Takes words out of the monthly allowance before the scan runs. Each update is
-- conditional on the limit, so parallel requests cannot overspend.
create function public.app_reserve(
  p_key text, p_subject text, p_words integer, p_limit integer,
  p_rate_subject text, p_rate_limit integer,
  p_ip_subject text default null, p_ip_limit integer default null
) returns jsonb
language plpgsql security definer set search_path = '' as $$
declare
  v_period date := app_private.this_month();
  v_used integer;
  v_hits integer;
begin
  perform app_private.check_key(p_key);
  if p_words <= 0 then raise exception 'invalid word count'; end if;

  insert into app_private.hits as h (subject, minute, count)
  values (p_rate_subject, date_trunc('minute', now()), 1)
  on conflict (subject, minute) do update set count = h.count + 1
  returning h.count into v_hits;
  if v_hits > p_rate_limit then
    return jsonb_build_object('ok', false, 'reason', 'rate');
  end if;

  insert into app_private.usage (subject, period) values (p_subject, v_period)
  on conflict do nothing;
  update app_private.usage set words = words + p_words
  where subject = p_subject and period = v_period and words + p_words <= p_limit
  returning words into v_used;
  if v_used is null then
    select words into v_used from app_private.usage
    where subject = p_subject and period = v_period;
    return jsonb_build_object('ok', false, 'reason', 'quota', 'used', v_used);
  end if;

  if p_ip_subject is not null then
    insert into app_private.usage (subject, period) values (p_ip_subject, v_period)
    on conflict do nothing;
    update app_private.usage set words = words + p_words
    where subject = p_ip_subject and period = v_period and words + p_words <= p_ip_limit;
    if not found then
      update app_private.usage set words = words - p_words
      where subject = p_subject and period = v_period;
      return jsonb_build_object('ok', false, 'reason', 'network', 'used', v_used - p_words);
    end if;
  end if;

  return jsonb_build_object('ok', true, 'used', v_used, 'period', v_period);
end $$;

-- Gives words back when a scan fails. Takes the period so a failure that crosses
-- midnight on the 1st credits the right month.
create function public.app_refund(
  p_key text, p_subject text, p_words integer, p_period date, p_ip_subject text default null
) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform app_private.check_key(p_key);
  update app_private.usage set words = greatest(0, words - p_words)
  where period = p_period and subject in (p_subject, p_ip_subject);
end $$;

create function public.app_account(p_key text, p_subject text, p_user uuid default null)
returns jsonb
language plpgsql security definer set search_path = '' as $$
declare v_sub jsonb; v_used integer;
begin
  perform app_private.check_key(p_key);
  select words into v_used from app_private.usage
  where subject = p_subject and period = app_private.this_month();
  select to_jsonb(s) into v_sub from public.subscriptions s where s.user_id = p_user;
  return jsonb_build_object('used', coalesce(v_used, 0), 'subscription', v_sub);
end $$;

create function public.app_log_scan(
  p_key text, p_user uuid, p_title text, p_words integer, p_score real, p_verdict text
) returns uuid
language plpgsql security definer set search_path = '' as $$
declare v_id uuid;
begin
  perform app_private.check_key(p_key);
  insert into public.scans (user_id, title, words, score, verdict)
  values (p_user, left(p_title, 80), p_words, p_score, p_verdict)
  returning id into v_id;
  return v_id;
end $$;

-- Records the Stripe customer for a user. If two tabs race, the first one wins and
-- both get the same customer id back.
create function public.app_set_customer(p_key text, p_user uuid, p_customer text) returns text
language plpgsql security definer set search_path = '' as $$
declare v_customer text;
begin
  perform app_private.check_key(p_key);
  insert into public.subscriptions as s (user_id, stripe_customer_id)
  values (p_user, p_customer)
  on conflict (user_id) do update
    set stripe_customer_id = coalesce(s.stripe_customer_id, excluded.stripe_customer_id)
  returning s.stripe_customer_id into v_customer;
  return v_customer;
end $$;

-- Writes the latest state fetched from Stripe. Returns false if the customer is
-- unknown (for example the account was deleted).
create function public.app_set_subscription(
  p_key text, p_customer text, p_subscription text, p_plan text, p_status text,
  p_interval text, p_period_end timestamptz, p_cancel boolean
) returns boolean
language plpgsql security definer set search_path = '' as $$
begin
  perform app_private.check_key(p_key);
  update public.subscriptions set
    stripe_subscription_id = p_subscription, plan = p_plan, status = p_status,
    billing_interval = p_interval, current_period_end = p_period_end,
    cancel_at_period_end = p_cancel, updated_at = now()
  where stripe_customer_id = p_customer;
  return found;
end $$;

create function public.app_delete_user(p_key text, p_user uuid) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform app_private.check_key(p_key);
  delete from auth.users where id = p_user;
  delete from app_private.usage where subject = 'u:' || p_user::text;
end $$;

-- Daily cron: drops old counters. The traffic also stops Supabase's free plan from
-- pausing the project for inactivity.
create function public.app_cleanup(p_key text) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform app_private.check_key(p_key);
  delete from app_private.hits where minute < now() - interval '1 hour';
  delete from app_private.usage where period < app_private.this_month() - interval '2 months';
end $$;

revoke all on all functions in schema app_private from public, anon, authenticated;
-- Callable with the publishable key, but useless without APP_SERVER_KEY.
grant execute on function
  public.app_reserve(text, text, integer, integer, text, integer, text, integer),
  public.app_refund(text, text, integer, date, text),
  public.app_account(text, text, uuid),
  public.app_log_scan(text, uuid, text, integer, real, text),
  public.app_set_customer(text, uuid, text),
  public.app_set_subscription(text, text, text, text, text, text, timestamptz, boolean),
  public.app_delete_user(text, uuid),
  public.app_cleanup(text)
to anon, authenticated;
