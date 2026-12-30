-- People who asked to hear when paid plans open. Only the owner can read it.
create table app_private.waitlist (
  email text primary key check (length(email) <= 254),
  plan text not null check (plan in ('premium', 'pro')),
  created_at timestamptz not null default now()
);
alter table app_private.waitlist enable row level security;

-- Returns false when one address asks too often.
create function public.app_join_waitlist(p_key text, p_email text, p_plan text, p_rate_subject text)
returns boolean
language plpgsql security definer set search_path = '' as $$
declare v_hits integer;
begin
  perform app_private.check_key(p_key);
  insert into app_private.hits as h (subject, minute, count)
  values (p_rate_subject, date_trunc('minute', now()), 1)
  on conflict (subject, minute) do update set count = h.count + 1
  returning h.count into v_hits;
  if v_hits > 5 then return false; end if;
  insert into app_private.waitlist (email, plan) values (lower(p_email), p_plan)
  on conflict (email) do update set plan = excluded.plan;
  return true;
end $$;
grant execute on function public.app_join_waitlist(text, text, text, text) to anon, authenticated;

create or replace function public.app_delete_user(p_key text, p_user uuid) returns void
language plpgsql security definer set search_path = '' as $$
begin
  perform app_private.check_key(p_key);
  delete from app_private.waitlist
  where email = (select lower(email) from auth.users where id = p_user);
  delete from auth.users where id = p_user;
  delete from app_private.usage where subject = 'u:' || p_user::text;
end $$;
