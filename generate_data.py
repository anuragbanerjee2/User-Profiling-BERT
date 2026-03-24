"""
Generate synthetic user activity data for BERT fine-tuning
Creates user action sequences simulating a Platts Connect-like platform
"""

import json
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Define action types
ACTION_TYPES = {
    'search_energy': 0,
    'search_metals': 1,
    'search_chemicals': 2,
    'search_agriculture': 3,
    'view_report': 4,
    'view_pricing': 5,
    'view_analysis': 6,
    'export_pdf': 7,
    'export_excel': 8,
    'filter_region': 9,
    'filter_date_range': 10,
    'compare_products': 11,
    'set_alert': 12,
    'view_news': 13,
}

# User behavior profiles
USER_PROFILES = {
    'energy_trader': {
        'weight': {
            'search_energy': 0.3,
            'view_pricing': 0.25,
            'set_alert': 0.15,
            'export_excel': 0.15,
            'compare_products': 0.15,
        },
        'num_users': 48
    },
    'analyst': {
        'weight': {
            'search_metals': 0.2,
            'view_analysis': 0.25,
            'view_report': 0.2,
            'filter_date_range': 0.15,
            'view_news': 0.2,
        },
        'num_users': 48
    },
    'risk_manager': {
        'weight': {
            'set_alert': 0.25,
            'filter_region': 0.2,
            'compare_products': 0.2,
            'view_pricing': 0.2,
            'export_pdf': 0.15,
        },
        'num_users': 32
    },
    'casual_browser': {
        'weight': {
            'view_report': 0.3,
            'view_news': 0.25,
            'search_agriculture': 0.2,
            'view_analysis': 0.15,
            'view_pricing': 0.1,
        },
        'num_users': 32
    }
}


def generate_user_activities(num_actions_per_user=100):
    """Generate initial batch of user activities"""
    logger.info("Generating initial user activities...")
    
    user_activities = []
    user_id = 0
    
    for profile_name, profile_data in USER_PROFILES.items():
        for _ in range(profile_data['num_users']):
            actions = np.random.choice(
                list(profile_data['weight'].keys()),
                size=num_actions_per_user,
                p=list(profile_data['weight'].values())
            )
            
            user_activities.append({
                'user_id': f'user_{user_id:04d}',
                'profile': profile_name,
                'actions': list(actions),
                'action_tokens': [ACTION_TYPES[a] for a in actions],
                'text_sequence': ' '.join(actions)
            })
            user_id += 1
    
    logger.info(f"Generated {len(user_activities)} users")
    return user_activities


def generate_extended_dataset(num_batches=1, actions_per_user=100):
    """
    Generate extended dataset with multiple batches of users
    
    Args:
        num_batches: Number of batches to generate (each batch = 160 users)
        actions_per_user: Actions per user sequence
    """
    logger.info(f"Generating extended dataset ({num_batches} batches)...")
    
    total_users = 0
    all_users = []
    
    for batch_id in range(num_batches):
        logger.info(f"  Batch {batch_id + 1}/{num_batches}")
        
        user_id = total_users
        for profile_name, profile_data in USER_PROFILES.items():
            for _ in range(profile_data['num_users']):
                actions = np.random.choice(
                    list(profile_data['weight'].keys()),
                    size=actions_per_user,
                    p=list(profile_data['weight'].values())
                )
                
                all_users.append({
                    'user_id': f'user_{user_id:05d}',
                    'profile': profile_name,
                    'actions': list(actions),
                    'action_tokens': [ACTION_TYPES[a] for a in actions],
                    'text_sequence': ' '.join(actions)
                })
                user_id += 1
        
        total_users = user_id
    
    logger.info(f"Total users generated: {total_users}")
    return all_users


def print_statistics(user_activities):
    """Print statistics about the generated data"""
    from collections import Counter
    
    profile_dist = Counter([u['profile'] for u in user_activities])
    
    logger.info("\n" + "=" * 70)
    logger.info("Dataset Statistics:")
    logger.info("=" * 70)
    logger.info(f"Total users: {len(user_activities)}")
    logger.info(f"Profile distribution:")
    for profile, count in profile_dist.items():
        print(f"  {profile}: {count}")
    
    actions_per_user = [len(u['actions']) for u in user_activities]
    logger.info(f"\nActions per user:")
    logger.info(f"  Min: {min(actions_per_user)}")
    logger.info(f"  Max: {max(actions_per_user)}")
    logger.info(f"  Mean: {np.mean(actions_per_user):.1f}")
    
    total_actions = sum(actions_per_user)
    logger.info(f"\nTotal action tokens: {total_actions}")
    logger.info(f"Unique action types: {len(ACTION_TYPES)}")
    logger.info("=" * 70 + "\n")


def save_data(user_activities, output_path="user_activities.json"):
    """Save user activities to JSON file"""
    logger.info(f"Saving data to {output_path}...")
    
    # Create output directory if needed
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(user_activities, f, indent=2, default=str)
    
    logger.info(f"✓ Data saved successfully ({Path(output_path).stat().st_size / 1024:.1f} KB)")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate user activity data")
    parser.add_argument(
        "--num_batches",
        type=int,
        default=1,
        help="Number of batches to generate (each batch = 160 users)"
    )
    parser.add_argument(
        "--actions_per_user",
        type=int,
        default=100,
        help="Number of actions per user"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="user_activities.json",
        help="Output file path"
    )
    
    args = parser.parse_args()
    
    logger.info("User Activity Data Generation")
    logger.info("=" * 70)
    
    # Generate data
    if args.num_batches == 1:
        user_activities = generate_user_activities(args.actions_per_user)
    else:
        user_activities = generate_extended_dataset(args.num_batches, args.actions_per_user)
    
    # Print statistics
    print_statistics(user_activities)
    
    # Save data
    save_data(user_activities, args.output)
    
    logger.info("✓ Data generation completed!")


if __name__ == "__main__":
    main()
